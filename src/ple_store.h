#pragma once
#include "model.h"
#include <psapi.h>
#include <memory>
#include <chrono>

// Single submitting thread, many reads in flight. The read-only file mapping
// remains the reference, but no payload byte is fetched through it in SSD mode.
class PleStore {
    static constexpr unsigned page = 4096, depth = 64, width = pleRowBytes;
    struct Entry {
        uint32_t key;
        Byte row[width];
    };
    struct Fragment {
        uint32_t block;
        unsigned short at;
        Byte offset, bytes;
        Byte *out;
    };
    struct Read {
        OVERLAPPED io;
        size_t begin, end;
    };
    struct Handle {
        HANDLE h = nullptr;
        ~Handle() { if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    } file, queue;
    struct Buffer {
        Byte *p = nullptr;
        void alloc(size_t n) {
            p = static_cast<Byte *>(VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            require(p != nullptr, "PLE allocation");
        }
        ~Buffer() { if (p) VirtualFree(p, 0, MEM_RELEASE); }
    } payload;
    using Clock = std::chrono::steady_clock;
    const Weights &weights;
    size_t base;
    vector<Entry> cache;
    vector<Fragment> parts;
    Read requests[depth]{};
    uint64_t lookups = 0, hits = 0, reads = 0, transferred = 0;
    unsigned pending = 0;
    double seconds = 0;
    IO_COUNTERS prev{};
    DWORD faults = 0;
    string mode;

    Entry &slot(unsigned id) { return cache[(id * 2654435761u) >> 11]; }
    void serve() {
        size_t pos = 0;
        unsigned available = 0;
        Read *next = nullptr;
        while (pos < parts.size() || pending) {
            if (pos < parts.size() && pending < depth) {
                Read &r = next ? *next : requests[available++];
                next = nullptr;
                r = {};
                r.begin = pos;
                const uint64_t off = uint64_t(parts[pos].block) * page;
                do { ++pos; } while (pos < parts.size() && parts[pos].block == parts[r.begin].block);
                r.end = pos;
                r.io.Offset = DWORD(off);
                r.io.OffsetHigh = DWORD(off >> 32);
                Byte *buf = payload.p + ( &r - requests ) * page;
                if (!ReadFile(file.h, buf, page, nullptr, &r.io))
                    require(GetLastError() == ERROR_IO_PENDING, "PLE read submission");
                ++pending;
                continue;
            }
            ULONG_PTR key;
            DWORD bytes;
            OVERLAPPED *done = nullptr;
            BOOL ok = GetQueuedCompletionStatus(queue.h, &bytes, &key, &done, INFINITE);
            if (done) --pending;
            require(ok && done, "PLE read completion");
            next = reinterpret_cast<Read *>(done);
            Byte *buf = payload.p + (next - requests) * page;
            ++reads;
            transferred += bytes;
            for (size_t i = next->begin; i < next->end; ++i) {
                auto &p = parts[i];
                require(p.at + p.bytes <= bytes, "truncated PLE page");
                memcpy(p.out + p.offset, buf + p.at, p.bytes);
            }
        }
    }

public:
    PleStore(const Weights &w, const string &root, const string &kind)
        : weights(w), base(w.table->host - w.b.p), mode(kind) {
        require(mode=="ram" || mode=="ssd" || mode=="mapped", "QRAFT_PLE_MODE must be mapped, ram or ssd");
#ifdef QRAFT_DYNAMIC5
        require(mode=="mapped", "Q5_1 PLE requires mapped rows");
#endif
        require(w.table->bytes == size_t(w.table->rows) * width, "PLE row width");
        report("start");
        if (mode=="mapped") return;
        size_t extra = mode=="ram" ? w.table->bytes : (sizeof(Entry) << 21) + depth * page;
        MEMORYSTATUSEX memory{};
        memory.dwLength = sizeof(memory);
        require(GlobalMemoryStatusEx(&memory) && memory.ullAvailPhys >= extra + (16ull << 30), "PLE host headroom");
        const string path = root + shardStem + "00002-of-00002.gguf";
        DWORD flags = mode=="ram" ? FILE_FLAG_SEQUENTIAL_SCAN : FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED;
        file.h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        require(file.h != INVALID_HANDLE_VALUE, "open PLE payload");
        LARGE_INTEGER size{};
        require(GetFileSizeEx(file.h,&size) && size_t(size.QuadPart)==w.b.size, "PLE file size");
        if (mode=="ram") {
            payload.alloc(w.table->bytes);
            LARGE_INTEGER at{};
            at.QuadPart = base;
            require(SetFilePointerEx(file.h, at, nullptr, FILE_BEGIN), "PLE seek");
            for (size_t j = 0; j < w.table->bytes;) {
                DWORD n = DWORD(std::min<size_t>(w.table->bytes - j, 8 << 20)), got;
                require(ReadFile(file.h, payload.p+j, n, &got, nullptr) && got==n, "PLE preload");
                j += got;
                transferred += got;
                ++reads;
            }
        } else {
            queue.h = CreateIoCompletionPort(file.h, nullptr, 0, 1);
            require(queue.h != nullptr, "create PLE completion port");
            payload.alloc(depth * page);
            cache.resize(1 << 21);
        }
    }
    PleStore(const PleStore &) = delete;
    ~PleStore() {
        if (pending) {
            CancelIoEx(file.h, nullptr);
            while (pending) {
                ULONG_PTR key;
                DWORD n;
                OVERLAPPED *p = nullptr;
                GetQueuedCompletionStatus(queue.h, &n, &key, &p, INFINITE);
                if (p) --pending;
            }
        }
    }
    bool direct() const { return mode=="ssd"; }
    const Byte *data() const { return mode=="ram" ? payload.p : weights.table->host; }

    // Batch rows across tokens. Scatter into their original positions before
    // installing complete rows, including those straddling a page boundary.
    template<class Record>
    void gather(const vector<int> &ids, int start, int n, Record *dest) {
        require(direct() && n>=0 && start>=0 && size_t(start)+n<=ids.size(), "PLE bounds");
        auto t = Clock::now();
        lookups += uint64_t(n)*16;
        for (int j = 0; j < n; j += 4096) {
            parts.clear();
            int end = std::min(j+4096,n);
            for (int i = j; i < end; ++i) {
                int k = start+i;
                auto rows = weights.hash(ids[k], k ? ids[k-1] : 248044, k>1 ? ids[k-2] : 248044);
                for (int r = 0; r < 16; ++r) {
                    unsigned id = rows[r];
                    Byte *out = dest[i].ple + width*r;
                    auto &entry = slot(id);
                    if (entry.key==id+1) {
                        memcpy(out, entry.row, width);
                        ++hits;
                        continue;
                    }
                    uint64_t off = base + uint64_t(id)*width;
                    unsigned p = unsigned(off/page), at = unsigned(off%page);
                    unsigned first = std::min(width,page-at);
                    parts.push_back({p,static_cast<unsigned short>(at),0,Byte(first),out});
                    if (first<width)
                        parts.push_back({p+1,0,Byte(first),Byte(width-first),out});
                }
            }
            if (parts.empty()) continue;
            std::sort(parts.begin(), parts.end(), [](const Fragment &a, const Fragment &b) { return a.block<b.block; });
            serve();
            for (auto &part : parts) {
                if (part.offset) continue;
                unsigned id = unsigned((uint64_t(part.block)*page+part.at-base)/width);
                auto &entry = slot(id);
                entry.key = id+1;
                memcpy(entry.row, part.out, width);
            }
        }
        seconds += std::chrono::duration<double>(Clock::now()-t).count();
    }
    void report(const char *phase) {
        IO_COUNTERS io{};
        PROCESS_MEMORY_COUNTERS counters{};
        require(GetProcessIoCounters(GetCurrentProcess(), &io) &&
                K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)), "PLE process stats");
        fprintf(stderr, "ple_mode=%s phase=%s rows=%llu hits=%llu reads=%llu bytes=%llu gather_ms=%.4f "
                "process_reads=%llu process_bytes=%llu faults=%lu ws=%zu peak_ws=%zu\n",
                mode.c_str(), phase, lookups, hits, reads, transferred, seconds*1000,
                io.ReadOperationCount-prev.ReadOperationCount,io.ReadTransferCount-prev.ReadTransferCount,
                counters.PageFaultCount-faults, counters.WorkingSetSize, counters.PeakWorkingSetSize);
        prev = io;
        faults = counters.PageFaultCount;
        lookups = hits = reads = transferred = 0;
        seconds = 0;
    }
};
