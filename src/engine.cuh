#pragma once
#include "qsa.cuh"
#include "signed_prompt.cuh"
#include "short_list.cuh"
#include "value_pairs.cuh"
#include "value_quads.cuh"
#include "index_panel.cuh"
#include "launch_clock.h"
#include "page_filter.cuh"
#include "kvfifo.cuh"
#ifdef QRAFT_DYNAMIC35
#include "ple_store.h"
#endif
#include <cfloat>
#include <cmath>
#include "grouped.cuh"
#include "route_pair.cuh"
#include "fusion_window.cuh"
#include "compact_down.cuh"
#include "quad_gate.cuh"
#include "eight_window.cuh"
#ifdef QRAFT_PAIRED_EXPERTS
#include "six_pair.cuh"
#include "folded_gate.cuh"
#endif
#include "ten_window.cuh"
#include "triple_gate.cuh"
#include "delta_group.cuh"
#include "lane_delta.cuh"
#include "decode.cuh"
#include "route_panel.cuh"
#include "panel_down.cuh"
#include "cold_gate.cuh"
#ifdef QRAFT_DYNAMIC5
#include "q5_gate.cuh"
#ifdef QRAFT_DYNAMIC5M
#include "six_verify.cuh"
#include "cold_down.cuh"
#include "prompt_six.cuh"
#endif
#endif
#include "relocate.cuh"
#include "mixer.cuh"
#include "verify_hc.cuh"
#include "inject_tile.cuh"
#include "tile_head.cuh"
#include "vector_q8.cuh"
#include "zipped_prompt.cuh"
#include "packed_norm.cuh"
#include "folded_prompt.cuh"
#include "parity_prompt.cuh"
#include "folded_mixer.cuh"
#ifdef QRAFT_REUSE_PREFILL
#include "reuse_prefill.h"
#endif
#include "paired_prompt.cuh"
#include "subwarp_q8.cuh"
#include "stream_narrow.cuh"
#include "host_workers.h"
#include "host_budget.h"
#include "host_pack.h"
#include "prefill_chunks.h"
#include "ple_rows.cuh"
#include "mix_rows.cuh"
#include <numeric>
#include <chrono>
#include <memory>
#include <map>
#ifdef QRAFT_CAPTURE_Q8
#include "../tests/capture_q8.cuh"
#elif defined(QRAFT_CAPTURE_SELECTION)
#include "../tests/capture_selection.cuh"
#endif
inline double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
constexpr size_t MiB = 1ull << 20;
struct Arena {
    Byte *data = nullptr;
    size_t size = 0, used = 0;
    bool borrowed = false, host = false;
    void alloc(size_t bytes, bool pinned = false) {
        size = bytes;
        host = pinned;
        if (!size)
            return;
        if (host)
            CHECK(cudaHostAlloc(&data, size, cudaHostAllocMapped));
        else
            CHECK(cudaMalloc(&data, size));
    }
    template <class T> T *get(size_t n) {
        size_t old = used;
        used += (n * sizeof(T) + 255) & ~size_t(255);
        require(used <= size, "arena overflow");
        return (T *)(data + old);
    }
    Arena() = default;
    Arena(const Arena &) = delete;
    ~Arena() {
        if (data && !borrowed) {
            if (host)
                cudaFreeHost(data);
            else
                cudaFree(data);
        }
    }
};
struct DeviceModel {
    Weights &file;
    Arena device, mapped;
#ifdef QRAFT_DYNAMIC35
    Arena tokenStore;
    Byte *tokenBase = nullptr;
#endif
    int hostLayers = 0;
    Bank banks[40]{};
    Byte *poolBase = nullptr;
    size_t poolSize = 0, overlayBytes = 0, kvBytes = 0, extraSlotsBytes = 0;
    Directory *directory = nullptr;
    bool elastic, hostPacked, hostSix, signedSix;
    DeviceModel(Weights &f, size_t reserve, int offload, bool mtp, bool elasticMode = false, size_t overlay = 0,
                bool kv = false, bool padBanks = false, HostWorkers *loader = nullptr, bool packOnHost = false,
                int maxHostLayers = 12, int kvTokens = kvfifo::defaultTokens, bool six = false,
                size_t flexibleBytes = 0, bool signedDown = false, HostBudget budget = {})
        : file(f), kvBytes(kv ? kvfifo::Layout(kvTokens).layer * kvfifo::count : 0), elastic(elasticMode),
          hostPacked(packOnHost), hostSix(six), signedSix(signedDown) {
        require(!budget.overlap || (elastic && loader), "host overlap requires an elastic worker team");
        require(budget.deviceMiB >= HostBudget::minDevice && budget.hostMiB >= HostBudget::minHost,
                "invalid memory floors");
        require(!signedSix || (six && loader && elastic), "signed packing requires host Q6 and workers");
        require(!hostSix || hostPacked, "Q6 packing needs host packing");
        require(maxHostLayers >= 0 && maxHostLayers <= 16, "host layer limit");
        require(!hostPacked || (loader && elastic), "packed experts need the parallel elastic loader");
        size_t available, total;
        CHECK(cudaMemGetInfo(&available, &total));
        cudaDeviceProp p;
        CHECK(cudaGetDeviceProperties(&p, 0));
        fprintf(stderr, "%s SM%d%d free=%zu total=%zu reserve=%zu\n", p.name, p.major, p.minor, available,
                total, reserve);
        require(available > 20ull * 1024 * MiB, "GPU occupied");
#ifdef QRAFT_DYNAMIC35
        // Resolve each token to a read-only UVA row. Keep the original block format
        // and fit the staged Input array inside every v223 sweep layout.
        require(!mtp && elastic, "Dynamic 3.5 supports the standalone DFlash path only");
        MEMORYSTATUSEX memory{};
        memory.dwLength = sizeof(memory);
        require(GlobalMemoryStatusEx(&memory) && budget.hostFits(memory.ullAvailPhys, f.embed->bytes),
                "insufficient host memory for token table");
        tokenStore.alloc(f.embed->bytes, true);
        memcpy(tokenStore.data, f.embed->host, f.embed->bytes);
        CHECK(cudaHostGetDevicePointer(&tokenBase, tokenStore.data, 0));
#endif
        auto skip = [&](const string &n) {
            return n == "token_embd.weight" || (!mtp && n.find("blk.40.") == 0);
        };
        auto host = [&](const string &n) {
            return n.find("_exps.") != string::npos && std::stoi(n.substr(4)) < hostLayers;
        };
        size_t pinned = 0, dev = 0, allBanks = 0;
        if (elastic) {
            reserve += 40 * sizeof(Directory) + 256;
            for (auto &[n, a] : file.a.tensors)
                if (!skip(n) && n.find("_exps.") != string::npos)
                    allBanks += a.bytes;
        }
        for (hostLayers = std::max(offload, 0);; hostLayers++) {
            dev = pinned = 0;
            for (auto &[n, a] : file.a.tensors)
                if (!skip(n))
                    (host(n) ? pinned : dev) += (a.bytes + 255) & ~size_t(255);
            // Leave the draft savings in flexible bank slots. A whole
            // extra resident layer would remove the prompt sweep workspace.
            if (dev + reserve + flexibleBytes + budget.deviceBytes() <= available)
                break;
            require(offload < 0 && hostLayers < maxHostLayers, "insufficient free VRAM");
        }
        if (elastic) {
            require(hostLayers >= 1 && hostLayers <= maxHostLayers,
                    "elastic mode needs at least one mapped layer");
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            require(GlobalMemoryStatusEx(&ms) && budget.hostFits(ms.ullAvailPhys, allBanks + kvBytes),
                    "insufficient host memory for expert backing");
            poolSize = allBanks - pinned;
            pinned = allBanks;
            dev += 40 * sizeof(Directory) + 256;
        }
        fprintf(stderr, "device_weights=%zu pinned_weights=%zu host_layers=%d\n", dev, pinned, hostLayers);
        // The caller has already reserved the staging bytes. Place them at
        // the end of the pool so decode can reclaim them between prefills.
        require(!overlay || (elastic && overlay >= 210 * MiB), "expert pool overlay");
        overlayBytes = overlay;
        if (padBanks) {
            // The capacity planner works in whole layers. Spend the remainder
            // in 8 MiB increments and leave room for graphs and CUDA overhead.
            require(elastic && overlay, "bank padding needs overlay");
            size_t keep = dev + reserve + budget.deviceBytes() + 160 * MiB;
            if (available > keep)
                extraSlotsBytes = (available - keep) / (8 * MiB) * (8 * MiB);
            fprintf(stderr, "bank_padding=%zu\n", extraSlotsBytes);
        }
        device.alloc(dev + overlay + kvBytes + extraSlotsBytes);
        mapped.alloc(pinned, true);
        if (elastic) {
            directory = device.get<Directory>(40);
            CHECK(cudaMemset(directory, 0, sizeof(Directory) * 40));
            poolBase = device.get<Byte>(poolSize + extraSlotsBytes + overlayBytes + kvBytes);
            // Fix the natural layout before changing the upload order. Resident
            // copies can drain while the CPU packs the remaining host planes.
            struct Upload {
                Tensor *weight;
                Byte *backing, *device;
            };
            Upload uploads[40][3];
            size_t start = 0;
            for (int i = 0; i < 40; ++i) {
                int plane = 0;
                auto &b = banks[i];
                string n = "blk." + std::to_string(i) + ".ffn_";
                b.backing = mapped.data + mapped.used;
                b.base = i < hostLayers ? poolBase : poolBase + start;
                for (auto role : {"gate", "up", "down"}) {
                    Tensor &a = file.a.tensors.at(n + role + "_exps.weight");
                    require(a.bytes % 4096 == 0, "unaligned expert");
                    Byte *dest = mapped.get<Byte>(a.bytes);
                    uploads[i][plane++] = {&a, dest, i < hostLayers ? nullptr : poolBase + start};
                    if (string(role) == "gate")
                        b.gate = int(a.bytes / 256);
                    if (string(role) == "up")
                        require(b.gate == int(a.bytes / 256), "expert stride");
                    if (string(role) == "down")
                        b.down = int(a.bytes / 256);
                    a.gpu = i < hostLayers ? dest : poolBase + start;
                    if (i >= hostLayers)
                        start += a.bytes;
                }
            }
            require(start == poolSize && mapped.used == pinned, "expert pool layout");
            for (int step = 0; step < 40; ++step) {
                int i = budget.loadLayer(step, hostLayers);
                for (int plane = 0; plane < 3; ++plane) {
                    const auto &job = uploads[i][plane];
                    const auto &a = *job.weight;
                    Byte *dest = job.backing;
                    if (loader) {
                        // Previously enqueued DMA reads immutable, disjoint ranges.
#ifndef QRAFT_DYNAMIC5
                        require(!hostSix || a.type != Q6K || plane == 2, "Q6 gate requires the Q5 build");
#endif
                        if (hostSix && a.type == Q6K && plane == 2) {
                            require(a.bytes == size_t(256) * 860160 && plane == 2, "Q6 expert plane");
                            loader->run(a.bytes / 6720, [&](size_t lo, size_t hi) {
                                if (signedSix) packSignedSix(dest+6720*lo,a.host+6720*lo,hi-lo);
                                else packHostSix(dest + 6720 * lo, a.host + 6720 * lo, hi - lo);
                            });
                        } else if (hostPacked && (a.type == Q4K || a.type == Q5K)) {
                            size_t stride = a.type == Q4K ? 144 : 176;
                            require(a.bytes % stride == 0, "incomplete host block");
                            loader->run(a.bytes / stride, [&](size_t lo, size_t hi) {
                                if (a.type == Q4K)
                                    packHostBlocks<false>(dest + stride * lo, a.host + stride * lo, hi - lo);
                                else
                                    packHostBlocks<true>(dest + stride * lo, a.host + stride * lo, hi - lo);
                            });
                        } else
                            loader->run(a.bytes / 4096, [&](size_t lo, size_t hi) {
                                memcpy(dest + 4096 * lo, a.host + 4096 * lo, 4096 * (hi - lo));
                            });
                        if (i >= hostLayers)
                            CHECK(cudaMemcpyAsync(job.device, dest, a.bytes, cudaMemcpyHostToDevice, 0));
                    } else
                        memcpy(dest, a.host, a.bytes);
                }
            }
            poolSize += extraSlotsBytes;
            if (loader)
                CHECK(cudaStreamSynchronize(0));
            else
                restoreBanks();
        }
        vector<std::pair<string, Tensor *>> sorted;
        for (auto &[n, a] : file.a.tensors)
            if (!skip(n) && !(elastic && n.find("_exps.") != string::npos))
                sorted.emplace_back(n, &a);
        std::sort(sorted.begin(), sorted.end(),
                  [](auto &a, auto &b) { return a.second->offset < b.second->offset; });
        for (auto &entry : sorted) {
            auto &a = *entry.second;
            bool pin = host(entry.first);
            Byte *dest = (pin ? mapped : device).get<Byte>(a.bytes);
            if (pin)
                memcpy(dest, a.host, a.bytes);
            else
                CHECK(cudaMemcpy(dest, a.host, a.bytes, cudaMemcpyHostToDevice));
            a.gpu = dest;
        }
        CHECK(cudaDeviceSynchronize());
    }
    void pack(Byte *temp) {
        for (auto &[name, t] : file.a.tensors) {
#ifdef QRAFT_DYNAMIC5M
            if (t.type == Q6K && t.gpu && name.find(".attn_qkv_gate.weight") != string::npos) {
                require(t.planes==1 && t.cols==2048 && t.rows==12288, "dense Q6 shape");
                dense_six::pack(t.gpu,temp);
                continue;
            }
#endif
            if (t.type != Q8 || !t.gpu || t.planes != 1)
                continue;
            if (name == "output.weight")
                continue; // packed in bounded stripes by packOutput
            require(t.cols % 128 == 0 && t.bytes <= 210 * MiB, "packing bounds");
            int blocks = t.cols * t.rows / 128;
            packQ8<<<(blocks + 7) / 8, 256>>>(t.gpu, temp, blocks);
            CHECK(cudaMemcpy((Byte *)t.gpu, temp, t.bytes, cudaMemcpyDeviceToDevice));
        }
        CHECK(cudaDeviceSynchronize());
    }
    void packOutput(Byte *temp) {
        const auto &t = file.a.tensors.at("output.weight");
        require(t.type == outputType && t.cols == 2048 && t.rows == 248320, "output shape");
        if (t.type == Q8) {
            constexpr int stripe = 62080;
            // packQ8 emits one value plane followed by one scale plane.
            // Compact forward, keeping scales out of unread source stripes.
            constexpr size_t values = stripe * 2048, scales = stripe * 128;
            static_assert(values + 5 * scales <= 210 * MiB);
            Byte *base = const_cast<Byte *>(t.gpu), *saved = temp + values + scales;
            for (int j = 0; j < 4; ++j) {
                packQ8<<<stripe * 2, 256>>>(base + j * (values + scales), temp, stripe * 16);
                CHECK(cudaMemcpy(base + j * values, temp, values, cudaMemcpyDeviceToDevice));
                CHECK(cudaMemcpy(saved + j * scales, temp + values, scales, cudaMemcpyDeviceToDevice));
            }
            CHECK(cudaMemcpy(base + 4 * values, saved, 4 * scales, cudaMemcpyDeviceToDevice));
            return;
        }
        const int stride = 248320 / 2;
        for (int j = 0; j < 2; j++) {
            Byte *dest = (Byte *)t.gpu + j * stride * 1680;
            packHead<<<stride, 256>>>(dest, temp);
            CHECK(cudaMemcpy(dest, temp, stride * 1680, cudaMemcpyDeviceToDevice));
        }
        CHECK(cudaDeviceSynchronize());
    }
    void restoreBanks() {
        CHECK(cudaMemcpy(poolBase, banks[hostLayers].backing, poolSize - extraSlotsBytes,
                         cudaMemcpyHostToDevice));
    }
};
struct Recurrent {
    float state[30][32 * 128 * 128];
    float conv[30][8192 * 3], ple[8192 * 9], tail[11][128 * 4];
};
// Optional diagnostic. Positions come from the live input so the same CUDA
// graph can record different chunks. This buffer is never read by inference.
__global__ void logPromptRoutes(const Input *tokens, const int *ids, Byte *out, int layer, int length, int b) {
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j < b * 8) {
        int pos = tokens[j / 8].pos;
        if (unsigned(pos) < unsigned(length))
            out[(layer * length + pos) * 8 + j % 8] = Byte(ids[j]);
    }
}

struct Scratch {
    static constexpr size_t bytes = 306004;
    F ngram;
    F res;
    F normalized;
    F gate;
    F lo;
    F input;
    F output;
    F x;
    F ba;
    F z;
    F k;
    F v;
    F iq;
    F ik;
    F router;
    F coeff;
    F up;
    F act;
    F routed;
    F sg;
    F shared;
    int *chosen;
    int *sel;
    void alloc(Arena &mem, int batch) {
        ngram = mem.get<float>(2048 * batch);
        res = mem.get<float>(8192 * batch);
        normalized = mem.get<float>(8192 * batch);
        gate = mem.get<float>(8192 * batch);
        lo = mem.get<float>(260 * batch);
        input = mem.get<float>(2048 * batch);
        output = mem.get<float>(2048 * batch);
        x = mem.get<float>(12288 * batch);
        ba = mem.get<float>(64 * batch);
        z = mem.get<float>(4096 * batch);
        k = mem.get<float>(512 * batch);
        v = mem.get<float>(512 * batch);
        iq = mem.get<float>(512 * batch);
        ik = mem.get<float>(128 * batch);
        router = mem.get<float>(256 * batch);
        coeff = mem.get<float>(8 * batch);
        up = mem.get<float>(4096 * batch);
        act = mem.get<float>(4096 * batch);
        routed = mem.get<float>(16384 * batch);
        sg = mem.get<float>(1 * batch);
        shared = mem.get<float>(2048 * batch);
        chosen = mem.get<int>(8 * batch);
        sel = mem.get<int>(512 * batch);
    }
};
#include <cuda_bf16.h>
// Include deferred residuals without changing target arithmetic.
__global__ void traceFeatures(const Input *tokens, C res, C val, C lo, bool pending, int layer,
                              __nv_bfloat16 *data) {
    int t = blockIdx.y, row = tokens[t].pos - 147952;
    if (row < 0 || row >= 2560)
        return;
    int j = threadIdx.x + blockIdx.x * 256;
    float sum = 0;
    for (int c = 0; c < 4; c++) {
        float x = res[t * 8192 + c * 2048 + j];
        if (pending)
            x += val[t * 2048 + j] * (2.f * sig(.25f * lo[t * 260 + 256 + c]));
        sum += x;
    }
    data[(row * 5 + layer) * 2048 + j] = __float2bfloat16(.25f * sum);
}
// Compare the next layer's HC-mixed attention input with the earlier
// four-channel residual mean. Both feature modes are observation only.
__global__ void traceMixed(const Input *tokens, C mixed, int layer, __nv_bfloat16 *features, int origin,
                           int rows) {
    int t = blockIdx.y, index = tokens[t].pos - origin;
    if (index < 0 || index >= rows)
        return;
    int j = blockIdx.x * 256 + threadIdx.x;
    features[(index * 5 + layer) * 2048 + j] = __float2bfloat16(mixed[t * 2048 + j]);
}
// Optional diagnostic journal for target verification. Record projections
// before the state-changing kernels. Later replay only the chosen prefix.
// All fields are contiguous per layer for stream-ordered device copies.
struct VerifyJournal {
    Recurrent before;
    float x[30][8 * 12288], beta[30][8 * 64], key[10][8 * 128], ple[8 * 8192];
    Byte active;
};
// Diagnostic only. Record logical page numbers before FIFO remapping.
// The expert step for this layer runs after attention, so its counter still
// points at the first row of this batch during graph replay.
__global__ void recordPages(unsigned short *out, const int *ids, const Directory *experts) {
    int row = experts->calls + blockIdx.x;
    int lane = threadIdx.x;
    if (row < 4096)
        out[row * 512 + lane] = static_cast<unsigned short>(ids[blockIdx.x * 512 + lane]);
}

#ifdef QRAFT_CAPTURE_NARROW
#include "../tests/capture_narrow.cuh"
#endif

#ifdef QRAFT_CAPTURE_GATE
#include "../tests/gate_sample.cuh"
#endif

struct Engine {
#ifdef QRAFT_DYNAMIC35
    PleStore *pleStore = nullptr;
    bool panelHeadQ8 = false;
    template<int T> void projectQ8(B w, C x) {
        launchPanel<2048,T,2,4,128>(s, w, x, verifyOutput, 248320, 2048, prefill.verifyScratch);
    }
#endif
    VerifyJournal *journal = nullptr;
    int journalWidth = 0;
    // The two DeltaNet banks are the existing live and rollback arrays. A
    // multi-row step reads the committed bank and writes the other. Scalar
    // steps update just the committed bank. The graph reads a stream-ordered
    // selector, so either parity can replay the same captured launch.
    bool rotateState = false, alternateState = false;
    void publishState() {
        require(!journalWidth, "publish uncommitted state");
        if (alternateState) {
            require(rotateState && journal, "missing alternate state");
            CHECK(cudaMemcpyAsync(state->state, journal->before.state, sizeof(state->state),
                                  cudaMemcpyDeviceToDevice, s));
            alternateState = false;
        }
    }
    void journalCopy(bool restore) {
        Recurrent *other = &journal->before;
        auto dst = restore ? state : other;
        auto src = restore ? other : state;
        // Convolution and QSA tails always use the primary addresses.
        static_assert(offsetof(Recurrent, conv) == sizeof(Recurrent::state));
        size_t offset = rotateState ? offsetof(Recurrent, conv) : 0;
        CHECK(cudaMemcpyAsync(reinterpret_cast<Byte *>(dst) + offset,
                              reinterpret_cast<const Byte *>(src) + offset, sizeof(Recurrent) - offset,
                              cudaMemcpyDeviceToDevice, s));
    }
    bool groupDelta = false, promptTaps = false, laneDelta = false, laneDelta64 = false;
    void updateDelta(int layer, C x, C ba, F out, int count, bool speculative) {
        auto first = state->state[layer];
        if (rotateState && journal) {
            auto second = journal->before.state[layer];
            if (speculative)
                bankDelta<true><<<1024, 128, 0, s>>>(x, ba, first, second, out, count, &journal->active);
            else
                bankDelta<false><<<1024, 128, 0, s>>>(x, ba, first, second, out, count, &journal->active);
        } else if (groupDelta && !decoding && !journal && (count == 256 || count == 240)) {
            // One 16-lane group owns two rows. Each group advances
            // time in order and writes the primary state once per chunk.
            recurrent::deltaGroup<16, 2, 4><<<256, 128, 0, s>>>(x, ba, first, out, count);
        } else {
            delta<<<1024, 128, 0, s>>>(x, ba, first, out, count);
        }
    }

    bool directJournal = false;
    void prepareFromJournal(const string &n, int layer, int count) {
        prepareJournal<<<dim3(64, count), 128, 0, s>>>(
            journal->x[layer], journal->beta[layer], journal->before.conv[layer], state->conv[layer],
            get(n + "ssm_conv1d.weight").fp(), get(n + "ssm_a").fp(), get(n + "ssm_dt.bias").fp(),
            work->x, work->ba);
    }
    bool replayGraph = false;
    void recordProjection(F dest, C src, size_t floats) {
        CHECK(cudaMemcpyAsync(dest, src, floats * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
    // Call immediately after a verified block and before the next run.
    // K/V beyond the committed position is invisible until overwritten.
    void commitPrefix(int keep) {
        require(journal && journalWidth >= 2 && keep >= 0 && keep <= journalWidth, "invalid verifier prefix");
        Range range("verification rollback");
        int width = journalWidth;
        journalWidth = 0;
        // The device selector stays fixed through rollback. A partial replay
        // recomputes from the same old bank into the speculative destination.
        if (rotateState && keep)
            alternateState = !alternateState;
        if (keep == width)
            return;
        if (!replayGraph || !graph || !keep) {
            replayPrefix(keep);
            return;
        }
        // Captures depend on the committed length only. All projections and
        // positions remain at the same device addresses across target widths.
        auto &exec = graphs[(directJournal ? -20000 : -10000) - keep];
        if (!exec) {
            cudaGraph_t g;
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            replayPrefix(keep);
            CHECK(cudaStreamEndCapture(s, &g));
            CHECK(cudaGraphInstantiate(&exec, g, 0));
            CHECK(cudaGraphDestroy(g));
        }
        CHECK(submission::launch(exec, s, submission::Replay));
    }
    void replayPrefix(int keep) {
        journalCopy(true);
        if (!keep)
            return;
        auto &a = *work;
        CHECK(cudaMemsetAsync(a.res, 0, keep * 8192 * sizeof(float), s));
        convolution<3>
            <<<32, 256, 0, s>>>(journal->ple, a.res, state->ple, get("blk.1.ple_conv1d.weight").gpu, keep);
        for (int i = 0; i < 40; i++) {
            string n = "blk." + std::to_string(i) + ".";
            if (i % 4 == 3) {
                int l = i / 4;
                pool<<<1, 128, 0, s>>>(tokens, journal->key[l], get(n + "indexer.k_norm.weight").fp(), cache[l],
                                       keep);
            } else {
                int l = i - i / 4;
                if (directJournal) {
                    prepareFromJournal(n, l, keep);
                    updateDelta(l, a.x, a.ba, a.z, keep, true);
                    continue;
                }
                auto x = journal->x[l], ba = journal->beta[l];
                convolution<1><<<32, 256, 0, s>>>(x, x, state->conv[l], get(n + "ssm_conv1d.weight").gpu, keep);
                prepare<<<dim3(32, keep), 128, 0, s>>>(x, ba, get(n + "ssm_a").fp(),
                                                       get(n + "ssm_dt.bias").fp());
                updateDelta(l, x, ba, a.z, keep, true);
            }
        }
        CHECK(cudaGetLastError());
    }
    __nv_bfloat16 *features = nullptr;
    bool mixedTaps = false;
    int featureOrigin = 147952, featureRows = 2560, minimumSlots = 192;
    DeviceModel &model;
    int cap, chunk, stride, chunks;
    Arena mem, stage, strip;
    Scratch single;
    int decodeRows = 2;
    F altScores = nullptr, altPartial = nullptr;
    static size_t stripBytes(int cap, int chunk) {
        return (size_t(chunk) * (Scratch::bytes + 4ull * ((cap + 3) / 4 + 16 * 33 * 258)) + 8191) &
               ~size_t(255);
    }
    void switchScratch() {
        if (!strip.data)
            return;
        work = decoding ? &single : &scratch;
        std::swap(partial, altPartial);
        std::swap(scores, altScores);
    }
    Recurrent *state;
    Cache cache[11];
    Scratch scratch, *work = &scratch;
    F logits, scores, partial;
    Groups *groups;
    MaxPair *top;
    bool directIO = false, mappedInput = false;
    Input *tokens, *pinned;
    HostWorkers *hostWorkers = nullptr;
    bool hostOverlap = false;
    Arena sweepHost;
    // Optional loans end at the prefill/decode barrier. The draft's feature
    // region remains live throughout and is never part of either buffer.
    Arena *sweepInputs = nullptr;
    Byte *sweepExtra = nullptr;
    size_t sweepExtraBytes = 0;
    bool futureKV = false;
    // Reserve a contiguous input range in the parked draft. The old input
    // arena then holds residuals. Neither buffer needs a new allocation.
    bool drainSweep = false;
    // Moving three more 8 MiB planes to input staging allows 312
    // chunks. Subtract exactly those planes from the residual budget.
    int parkedPlanes() const { return drainSweep ? 22 : 19; }
    SweepPlan futurePlan(int pos, int limit, int *parked = nullptr) const {
        constexpr int plane = 8192 * sizeof(float);
        static_assert(16 * kvfifo::rowBytes == plane);
        size_t bytes = size_t(plane) * chunk;
        require(!decoding && wideSweep && sweepExtra && hostWorkers && sweepInputs &&
                    !sweepInputs->used && !sweepInputs->host && sweepExtraBytes >= parkedPlanes() * bytes &&
                    pos >= 0 && pos <= cap && model.hostLayers < 39, "invalid future KV sweep");
        int permanent = int(sweepSpace() / bytes + sweepExtraBytes / bytes + sweepInputs->size / bytes)
                        - parkedPlanes();
        if (useTen()) {
            require(drainSweep && parkedPlanes()==22, "ten-chunk staging");
            auto w = windowSweep(pos, cap, chunk, model.hostLayers + int(pipeline), permanent, limit, sizeof(Input));
            if (parked) *parked = w.inputPlanes;
            return w.plan;
        }
        int inputs = parkedPlanes() * plane / sizeof(Input);
        return cacheSweep(pos, cap, chunk, model.hostLayers + int(pipeline), permanent,
                          std::min(limit, inputs), drainSweep);
    }
    int sweepCapacity() const {
        if (futureKV)
            return futurePlan(0, cap / chunk).count;
        if (!sweepInputs)
            return int(sweepSpace() / ((sizeof(Input) + 8192 * sizeof(float)) * chunk));
        size_t plane = size_t(chunk) * 8192 * sizeof(float);
        require(!decoding && sweepExtra && sweepInputs->used == 0 && !sweepInputs->host, "invalid sweep loan");
        return int(std::min(sweepInputs->size / (chunk * sizeof(Input)),
                            sweepSpace() / plane + sweepExtraBytes / plane));
    }
    bool wideSweep = false;
    size_t sweepPayload = 0;
    int sweepCopies = 0;
    // Reserve all extra residuals and FFN inputs before borrowing any
    // future KV rows. The first two residuals use the usual scratch.
    static constexpr size_t fourWindowBytes = 24 * MiB, sixWindowBytes = 44 * MiB;
    static constexpr size_t eightWindowBytes = 64 * MiB;
    bool useEight() const {
        // Keep the six-chunk path for short contexts. The exact panel
        // loan includes 256-byte alignment for lists and router arrays.
        return eightChunks && chunk == 256 && chunks == 33 &&
               size_t(chunk)*(16*chunks*258+stride)*sizeof(float) >= 144877056;
    }
    static constexpr size_t tenWindowBytes = 90 * MiB, tenRecordsOffset = 84 * MiB;
    bool useTen() const {
        return tenChunks && useEight() && size_t(chunk)*(16*chunks*258+stride)*sizeof(float) >= 176900608;
    }
    static Input *tenRecords(F extra) {
        static_assert(tenRecordsOffset + 2560*sizeof(Input) <= tenWindowBytes);
        return reinterpret_cast<Input *>(extra + tenRecordsOffset/sizeof(float));
    }
    size_t windowBytes() const {
        if (useTen()) return tenWindowBytes;
        if (useEight()) return eightWindowBytes;
        return sixChunks ? sixWindowBytes : fourChunks ? fourWindowBytes : 0;
    }
    size_t sweepSpace() const {
        return 210 * MiB + (wideSweep ? model.extraSlotsBytes : 0) - windowBytes();
    }
    cudaStream_t s, side = nullptr;
    cudaEvent_t forkEvent = nullptr, joinEvent = nullptr;
    // Optional diagnostics only. External events become graph nodes, so
    // elapsed time excludes enqueue overhead before the first transfer.
    cudaEvent_t measureStart = nullptr, measureEnd = nullptr;
    vector<float> graphSamples;
    void timedGraph() {
        CHECK(cudaEventCreate(&measureStart));
        CHECK(cudaEventCreate(&measureEnd));
        graphSamples.reserve(1024);
    }
    void reportTimes() {
        if (graphSamples.empty())
            return;
        fprintf(stderr, "graph_ms");
        for (float t : graphSamples)
            fprintf(stderr, " %.6f", t);
        fprintf(stderr, "\n");
        graphSamples.clear();
    }
    void enableOverlap() {
        CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&forkEvent, cudaEventDisableTiming));
        CHECK(cudaEventCreateWithFlags(&joinEvent, cudaEventDisableTiming));
    }
    // During prefill, side and its events belong to the next layer's
    // transfer. Use an independent fork for selection inside each graph.
    cudaStream_t prefillSelector = nullptr;
    cudaEvent_t scoresReady = nullptr, selectionReady = nullptr;
    void enablePrefillSelector() {
        require(!prefillSelector, "prefill selector already enabled");
        CHECK(cudaStreamCreateWithFlags(&prefillSelector, cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&scoresReady, cudaEventDisableTiming));
        CHECK(cudaEventCreateWithFlags(&selectionReady, cudaEventDisableTiming));
    }
    std::map<int, cudaGraphExec_t> graphs;
    bool graph, warpSelect = false, groupedMode = false, variant = false;
    string traceDir;
    float decay = .985f;
    Arena phaseStorage;
    F phaseHeat = nullptr;
    bool inputHeat = false;
    void setInputHeat(bool known) {
        if (!phaseHeat || inputHeat == known)
            return;
        require(decoding && !journalWidth, "phase switch outside decode boundary");
        switchPhaseHeat<<<40, 256, 0, s>>>(phaseHeat, nullptr);
        CHECK(cudaGetLastError());
        inputHeat = known;
    }
    bool rowAging = false;
    bool slim = false, earlyGraph = false, bins = false, narrowList = false, shareSM = false, poolRank = false,
         pairedMix = false, shortKeys = false, vecMixer = false, codes = false, gatherKV = false,
         prepIndex = false, groupScores = false, relocate = false, scoreTiles = false, narrow = false,
         warpMix = false, jointExpert = false, oneStep = false, pooled = false, filter = false,
         fuseMixer = false, alternateMixer = false;
    void enableMixer() {
        require(chunk >= 2 && wide && fusedHc && bankMode, "fused mixer needs wide and resident");
        if (laneMixer)
            CHECK((cudaFuncSetAttribute(teamDown<4, 4, 64, false, 4, true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, 67584)));
        else if (vecMixer)
            CHECK((cudaFuncSetAttribute(teamDown<4, 4, 64, false, 4>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, 67584)));
        else
            CHECK(
                (cudaFuncSetAttribute(teamDown<4, 4, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 67584)));
        fuseMixer = true;
    }
    bool wide = false, regSelect = false, warmMixer = false, queryReuse = false;
    bool directKernels = false;
    bool tileKV = false, fastAttention = false, hcVectors = false, eightHeads = false;
#ifdef QRAFT_REUSE_PREFILL
    bool reusePrefill = false;
#endif
    bool signedPrompt = false, parityPrompt = false;
    bool promptFilter = false, boundedValues = false;
    bool pairValues = false, quadValues = false;
    bool fusedHc = false, fusedExperts = false;
    bool blockSelect = false, sweepMode = false, bankMode = false, decoding = false;
    F verifyOutput = nullptr;
    int blockHc = 0;
    bool blockOverlap = false;
    bool quadRoutes = false, blockRouter = false;
    bool vectorHead = false, rankBanks = false, vectorExperts = false;
    bool verifyPairs = false, verifyDown = false;
    MaxPair *capturedList = nullptr;
    // Pinned verification output is stable for the lifetime of every width graph.
    Arena verifyHost;
    MaxPair *verifyList = nullptr;
    void enableVerifyList() {
        require(graph && !capturedList && !verifyList && verifyOutput && !directIO && !mappedInput,
                "graph shortlist requires staged verifier");
        verifyHost.alloc(8 * 485 * 4 * sizeof(MaxPair), true);
        verifyList = verifyHost.get<MaxPair>(8 * 485 * 4);
    }
    int *locality = nullptr;
    Byte *promptRoutes = nullptr;
    int promptLength = 0;
    Byte *expertAudit = nullptr;
    unsigned short *pageAudit = nullptr;
    vector<int> pageOrder;
    bool midWidths = false, jointPanels = false;
    bool finishGate = false, finishPanel = false;
    bool singleGateEnabled = false, singleOverlap = false, pageFilter = false;
    bool canJoin(const Tensor &t, int rows) const {
        return t.type == Q8 && t.cols == 2048 && t.rows == rows && t.planes == 1;
    }
    bool blockWidth(int b) const {
        return b == 2 || b == 4 || b == 8 || (midWidths && (b == 3 || b == 6));
    }
    bool overlapDown = false, byteGate = false;
    bool laneUp = false, laneDown = false;
    bool interleaveGate = false, multiRow = false;
    bool rowQ8 = false, scorePanel = false, quadIndex = false;
    bool packMix = false, packOutput = false, warpCombine = false;
#ifdef QRAFT_DYNAMIC5M
    bool panelGdnQ6 = false, promptGdnQ6 = false;
#endif
    bool mixedPanel(int b) const {
        return packMix && mixBatch && blockHc == 2 && verifyOutput && decoding && !laneUp && blockWidth(b);
    }
    bool panelDownEnabled = false, routePanelEnabled = false;
    int coldGates = 0;
#ifdef QRAFT_DYNAMIC5M
    bool overlapColdDown = false;
#endif
    bool tileNorm = false, groupThree = false, shiftGate = false, tileOutput = false;
    bool shortGate = false, vectorGate = false;
    bool laneMixer = false, biasGate = false, signedOutput = false, finishDown = false;
    void packSignedOutput() {
        require(decoding && !signedOutput && headLayout && vectorHead && verifyOutput, "signed head transition");
        sync();
        auto p=const_cast<Byte *>(get("output.weight").gpu);
        recodeSix<512><<<248320,256,0,s>>>(p);
        sync();
        signedOutput=true;
    }
    // Change the 78 post-injection matrices only after the last prefill call.
    // No other consumer can use those planes in their original layout.
    void packLaneMixer() {
        require(decoding && !laneMixer && !fuseMixer && vecMixer && wide && hcVectors &&
                blockHc == 2 && verifyOutput && prefill.packed, "lane mixer transition");
        sync();
        const double start = now();
        size_t count = 0;
        for (int l = 0; l < 40; l++) {
            for (int ffn = (l < 2); ffn <= 1; ffn++) {
                auto name = "blk." + std::to_string(l) + (ffn ? ".hc_ffn_" : ".hc_attn_");
                const auto &w = get(name + "down_inject.weight");
                require(w.type == Q8 && w.cols == 8192 && w.rows == 260 && w.planes == 1 &&
                        w.gpu && w.bytes == 260*8192*17/16, "lane mixer tensor shape");
                laneInPlace<<<260*8,64,0,s>>>(const_cast<Byte *>(w.gpu));
                count++;
            }
        }
        sync();
        require(count == 78, "lane mixer count");
        laneMixer = true;
        fprintf(stderr,"lane_mixer=%zu bytes=%zu ms=%.4f\n",count,count*260*8192,1000*(now()-start));
    }
    bool maskRoutes = false, sharedGroup = false, dualGate = false, warpScales = false;
    int keepExperts = 0, deferExperts = 0;
    double prefixWeight = 0;
    F indexProbes = nullptr;
    int probePrompt = 0;
    int sweptLayer = -1;
    bool tailStep = false; // Preserve the ordinary final forward's projection choices.
    bool pipeline = false, special = false, combined = false, headLayout = false, bankLayout = false;
    Byte *sweptBase = nullptr;
    Bank live[40]{};
    vector<double> prior;
    void loadPrior(const string &path) {
        std::ifstream in(path, std::ios::binary);
        int header[3]{};
        in.read((char *)header, sizeof(header));
        require(in.good() && header[0] == 0x52545134 && header[1] == 1 && header[2] > 0 && header[2] <= 1048576,
                "invalid routing prior");
        for (int l = 0; l < 40; l++) {
            int row[256]{};
            in.read((char *)row, sizeof(row));
            long long sum = 0;
            for (int n : row) {
                require(n >= 0 && n <= header[2], "invalid routing count");
                prior.push_back(n / (8. * header[2]));
                sum += n;
            }
            require(in.good() && sum == 8ll * header[2], "inconsistent routing counts");
        }
        require(in.peek() == EOF, "oversize routing prior");
    }
    Arena kvHost, kvMeta, kvHistory;
    bool protectHits = false;
    kvfifo::Touches *touches(int i) {
        return protectHits ? reinterpret_cast<kvfifo::Touches *>(kvHistory.data) + (i - kvfifo::first) : nullptr;
    }
    bool splitPages = false;
    vector<float> kvPrior;
    int kvReported = 0, kvOccupied = kvfifo::firstSuffix, kvWindow = kvfifo::prefix;
    size_t compactBytes() const { return kvfifo::removedAfter(kvfifo::first - 1, splitPages, kvWindow); }
    kvfifo::Directory *kvTable(int i) {
        return reinterpret_cast<kvfifo::Directory *>(kvMeta.data) + (i - kvfifo::first);
    }
    Byte *kvBacking(int i) { return kvHost.data + (i - kvfifo::first) * kvWindow * kvfifo::page; }
    Byte *kvLocal(int i) {
        return model.poolBase + model.poolSize + model.overlayBytes + kvfifo::Layout(cap, splitPages, kvWindow).after(i);
    }
    void loadKV(const string &path) {
        require(kvWindow >= kvfifo::prefix && kvWindow <= kvfifo::maxWindow &&
                    kvWindow * 4 <= kvOccupied && kvOccupied <= cap && kvWindow <= stride,
                "invalid immutable KV range");
        std::ifstream in(path, std::ios::binary);
        int h[4]{};
        in.read((char *)h, sizeof(h));
        require(in.good() && h[0] == 0x514b5634 && h[1] == 1 && h[2] == kvfifo::prefix &&
                    h[3] == kvfifo::probes,
                "invalid KV prior");
        kvPrior.resize(kvfifo::probes * 10 * 512);
        in.read((char *)kvPrior.data(), kvPrior.size() * sizeof(float));
        require(in.good() && in.peek() == EOF, "wrong KV prior size");
        for (float v : kvPrior)
            require(std::isfinite(v) && fabsf(v) < 1.e6f, "invalid KV query");
        kvMeta.alloc(sizeof(kvfifo::Directory) * kvfifo::count);
        if (protectHits)
            kvHistory.alloc(sizeof(kvfifo::Touches) * kvfifo::count);
        kvHost.alloc(kvfifo::count * kvWindow * kvfifo::page, true);
    }
    void compactKV() {
        Range scope("compact prompt KV");
        double begin = now();
        kvReported = 0;
        if (protectHits)
            CHECK(cudaMemsetAsync(kvHistory.data, 0, kvHistory.size, s));
        vector<int> order(kvWindow);
        vector<float> avg(kvWindow);
        auto temp = std::make_unique<kvfifo::Directory>();
        auto buffer = model.poolBase + model.poolSize;
        static_assert(kvfifo::maxPages * kvfifo::page < 210 * MiB);
        kvfifo::prepare<<<1, kvfifo::probes, 0, s>>>(tokens, kvWindow);
        // Highest layers first. Each destination starts at or above the original
        // layer. Stage the selected pages to handle overlap within a layer.
        for (int i = 9; i >= kvfifo::first; i--) {
            auto src = cache[i].kv;
            CHECK(cudaMemcpyAsync(kvBacking(i), src, kvWindow * kvfifo::page, cudaMemcpyDeviceToHost, s));
            CHECK(cudaMemcpyAsync(work->iq, kvPrior.data() + i * kvfifo::probes * 512, kvfifo::probes * 512 * 4,
                                  cudaMemcpyHostToDevice, s));
            scoreGroups<8, 2><<<dim3(64, kvfifo::probes / 2), 128, 0, s>>>(tokens, work->iq, cache[i], scores,
                                                                           stride, kvfifo::probes);
            kvfifo::average<<<(kvWindow + 255) / 256, 256, 0, s>>>(scores, partial, stride, kvWindow);
            CHECK(cudaMemcpyAsync(avg.data(), partial, avg.size() * 4, cudaMemcpyDeviceToHost, s));
            sync();
            for (int j = 0; j < kvWindow; j++) {
                require(std::isfinite(avg[j]), "nonfinite placement score");
                order[j] = j;
                if (j < 512 || j >= kvWindow - 512)
                    avg[j] = FLT_MAX;
                temp->slot[j] = -1;
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return avg[a] < avg[b]; });
            if (pageAudit)
                std::copy(order.begin(), order.end(), pageOrder.begin() + (i - kvfifo::first) * kvWindow);
            const int pages = kvfifo::pages(i, splitPages);
            for (int j = 0; j < pages; j++) {
                int key = order[j + kvWindow - pages];
                temp->slot[key] = j;
                temp->owner[j] = key;
            }
            CHECK(cudaMemcpyAsync(kvTable(i), temp.get(), sizeof(*temp), cudaMemcpyHostToDevice, s));
            kvfifo::gather<<<pages, 256, 0, s>>>(kvTable(i), (const uint4 *)src, (uint4 *)buffer);
            kvfifo::Layout(cap, splitPages, kvWindow).preserve(s, model.poolBase + model.poolSize + model.overlayBytes, i,
                                         kvOccupied);
            CHECK(cudaMemcpyAsync(kvLocal(i), buffer, pages * kvfifo::page, cudaMemcpyDeviceToDevice,
                                  s));
        }
        sync();
        fprintf(stderr, "prompt_kv pinned=%zu reclaimed=%zu ms=%.3f\n", kvHost.size, compactBytes(),
                (now() - begin) * 1000);
    }
    void reportKV() {
        int total = 0;
        for (int i = kvfifo::first; i < 10; i++) {
            int v = 0;
            CHECK(cudaMemcpy(&v, &kvTable(i)->total, 4, cudaMemcpyDeviceToHost));
            total += v;
        }
        fprintf(stderr, "kv_misses=%d kv_link_bytes=%zu\n", total - kvReported,
                (total - kvReported) * kvfifo::page);
        kvReported = total;
    }
    void enterPrefill() {
        if (decoding) {
            sync();
            model.restoreBanks();
            CHECK(cudaMemsetAsync(model.directory, 0, 40 * sizeof(Directory), s));
            decoding = false;
            switchScratch();
        }
    }
    void enterDecode(const std::function<void()> &finalizeLayout = {},
                     const std::function<void()> &recordGraphs = {}) {
        require(!recordGraphs || (finalizeLayout && relocate && model.hostSix && !earlyGraph),
                "overlapped graph capture requires final layouts and host-packed relocation");
        require(!model.hostPacked || (relocate && codes && bankLayout && oneStep && !pooled),
                "packed decoder layout");
        if (!bankMode || decoding)
            return;
        sync();
        double t = now();
        vector<Directory> table(40);
        CHECK(cudaMemcpy(table.data(), model.directory, sizeof(Directory) * 40, cudaMemcpyDeviceToHost));
        size_t bytes = 0;
        for (auto b : model.banks)
            bytes += b.bytes();
        if (model.kvBytes)
            compactKV();
        size_t available = model.poolSize + model.overlayBytes + (model.kvBytes ? compactBytes() : 0);
        int slots = int(available / bytes);
        require(slots >= 8 && slots < 256, "bank capacity");
        vector<int> capacity(40, slots);
        auto ranks = prior;
        if (keepExperts || deferExperts || prefixWeight) {
            require(rankBanks && relocate && !pooled && !poolRank && codes && prior.size() == 40 * 256,
                    "tiered cache requires ranked relocated banks");
            require(keepExperts >= 0 && keepExperts <= 128 && deferExperts >= 0 && deferExperts <= 192 &&
                        prefixWeight >= 0 && prefixWeight <= 1,
                    "invalid expert policy");
            for (int l = 0; l < 40 && prefixWeight > 0; l++) {
                auto &d = table[l];
                auto sum = std::accumulate(d.histogram, d.histogram + 256, 0ll);
                require(sum > 0, "missing prefix routing histogram");
                for (int j = 0; j < 256; j++) {
                    int k = l * 256 + j;
                    ranks[k] = (prior[k] + prefixWeight * double(d.histogram[j]) / sum) / (1. + prefixWeight);
                }
            }
        }
        if (rankBanks) {
            // Size each layer by marginal prior probability per byte. Keep
            // separate directories so simultaneous verification misses can
            // only evict experts outside the entire active block.
            require(!pooled && !poolRank && prior.size() == 40 * 256 && slots >= minimumSlots &&
                        minimumSlots >= keepExperts + 64,
                    "ranked bank layout");
            vector<int> order;
            for (int i = 0; i < 40 * 256; ++i)
                order.push_back(i);
            auto value = [&](int i) { return ranks[i] / model.banks[i / 256].bytes(); };
            std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return value(x) > value(y); });
            vector<int> seen(40, 0);
            capacity.assign(40, minimumSlots);
            size_t left = available - minimumSlots * bytes;
            for (int id : order) {
                int l = id / 256;
                size_t cost = model.banks[l].bytes();
                if (++seen[l] > minimumSlots && cost <= left) {
                    ++capacity[l];
                    left -= cost;
                }
            }
            fprintf(stderr, "ranked_banks min=%d max=%d remaining=%zu\n",
                    *std::min_element(capacity.begin(), capacity.end()),
                    *std::max_element(capacity.begin(), capacity.end()), left);
        }
        size_t used = 0;
        for (int i = 0; i < 40; i++) {
            live[i] = model.banks[i];
            live[i].slots = capacity[i];
            live[i].base = model.poolBase + used;
            used += size_t(capacity[i]) * live[i].bytes();
            int bias = 0;
            if (pooled) {
                int first = i < 16 ? 0 : i < 24 ? 16 : 24, end = i < 16 ? 16 : i < 24 ? 24 : 40;
                require(live[first].gate == live[i].gate && live[first].down == live[i].down, "pool format");
                live[i].base = live[first].base;
                live[i].slots = (end - first) * slots;
                bias = (i - first) * slots;
            }
            Directory &d = table[i];
            int ids[256];
            long long total = 0;
            for (int j = 0; j < 256; j++) {
                ids[j] = j;
                total += d.histogram[j];
                d.slot[j] = -1;
            }
            // The prior seeds slot ownership and the replacement counters only.
            // Model logits, attention, sampling and expert selection do not use it.
            auto rank = [&](int j) {
                double p = double(d.histogram[j]) / (total ? total : 1);
                return ranks.empty() ? p : ranks[i * 256 + j];
            };
            if (!poolRank)
                std::stable_sort(ids, ids + 256, [&](int a, int b) { return rank(a) > rank(b); });
            d.keep = keepExperts;
            d.limit = capacity[i];
            // Only defer transfers for CPU-only layers. Locally resident
            // prefill weights cost no PCIe traffic to retain.
            d.loaded = i < model.hostLayers ? std::max(d.keep, d.limit - deferExperts) : d.limit;
            require(!keepExperts || d.limit - d.keep >= 64, "need room for all eight routes per position");
            for (int j = 0; j < 256; j++) {
                if (!poolRank && j < d.loaded)
                    d.slot[ids[j]] = bias + j;
                d.heat[j] = float((pooled ? 16. : 256.) * rank(j));
            }
        }
        if (poolRank) {
            // Rank residents across layers without changing pool boundaries or
            // per-expert heat. Tie order is layer first, then local expert ID.
            require(pooled && prior.size() == 40 * 256, "ranked pool prior");
            for (int first : {0, 16, 24}) {
                int end = first == 0 ? 16 : first == 16 ? 24 : 40;
                vector<int> order;
                for (int id = first * 256; id < end * 256; id++)
                    order.push_back(id);
                std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return prior[x] > prior[y]; });
                for (int slot = 0; slot < live[first].slots; slot++) {
                    int id = order[slot];
                    table[id / 256].slot[id % 256] = slot;
                }
            }
        }
        if (rankBanks) {
            int loaded = 0, total = 0;
            size_t deferred = 0;
            for (int i = 0; i < 40; i++) {
                loaded += table[i].loaded;
                total += table[i].limit;
                deferred += size_t(table[i].limit - table[i].loaded) * live[i].bytes();
            }
            fprintf(stderr,
                    "expert_cache keep=%d prefix_weight=%.8g loaded=%d capacity=%d deferred_bytes=%zu\n",
                    keepExperts, prefixWeight, loaded, total, deferred);
        }
        require(used <= available, "bank size");
        if (finalizeLayout) {
            // The relative bank addresses and decode scratch are final. Recode
            // the head and mixer before submitting the long mapped page move.
            decoding = true;
            switchScratch();
            finalizeLayout();
        }
        CHECK(
            cudaMemcpyAsync(model.directory, table.data(), sizeof(Directory) * 40, cudaMemcpyHostToDevice, s));
        if (phaseHeat) {
            switchPhaseHeat<<<40, 256, 0, s>>>(phaseHeat, model.directory);
            CHECK(cudaGetLastError());
            inputHeat = false;
        }
        if (relocate)
            relocateBanks(s, model.poolBase, used, model.banks, live, model.hostLayers, table, groups,
                          sizeof(Groups), recordGraphs);
        for (int i = 0; i < 40 && !model.hostSix; i++)
            if (model.hostPacked)
                loadPackedBank<true, true, true>
                    <<<dim3(8, 256, 3), 128, 0, s>>>(live[i], model.directory + i, true);
            else if (codes)
                loadPackedBank<true, true><<<dim3(8, 256, 3), 128, 0, s>>>(live[i], model.directory + i, true);
            else if (relocate)
                loadPackedBank<true><<<dim3(8, 256, 3), 128, 0, s>>>(live[i], model.directory + i, true);
            else if (bankLayout)
                loadPackedBank<<<dim3(8, 256, 3), 128, 0, s>>>(live[i], model.directory + i, true);
            else
                fillBank<<<dim3(8, 256, 3), 128, 0, s>>>(live[i], model.directory + i, true);
        if (!finalizeLayout) {
            decoding = true;
            switchScratch();
        }
        if (earlyGraph) {
            // Recording does not run the kernels. Build the fixed batch-one
            // graph on the CPU while the GPU repacks the newly placed banks.
            double start = now();
            auto exec = captured(1, true, capturedList != nullptr);
            CHECK(cudaGraphUpload(exec, s));
            fprintf(stderr, "early_graph_ms=%.3f\n", (now() - start) * 1000);
        }
        sync();
        fprintf(stderr, "bank_init slots=%d bytes=%zu ms=%.3f\n", slots, used, (now() - t) * 1000);
    }
    void bankReport() {
        if (!decoding)
            return;
        vector<Directory> table(40);
        CHECK(cudaMemcpy(table.data(), model.directory, sizeof(Directory) * 40, cudaMemcpyDeviceToHost));
        if (model.kvBytes)
            reportKV();
        long long bytes = 0;
        int misses = 0, steps = table[0].calls;
        for (int i = 0; i < 40; i++) {
            misses += table[i].faults;
            bytes += 1ll * table[i].faults * live[i].bytes();
            table[i].calls = table[i].faults = 0;
        }
        fprintf(stderr, "bank_steps=%d misses=%d link_bytes=%lld\n", steps, misses, bytes);
        CHECK(cudaMemcpy(model.directory, table.data(), sizeof(Directory) * 40, cudaMemcpyHostToDevice));
    }
    template <class T> void trace(const string &name, const T *d, size_t n) {
        if (traceDir.empty())
            return;
        sync();
        vector<T> h(n);
        CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
        std::ofstream out(traceDir + "/" + name, std::ios::binary);
        out.write((char *)h.data(), n * sizeof(T));
        require(out.good(), "trace write " + name);
    }
    static size_t bytes(int cap, int chunk, bool mtp = false) {
        return sizeof(Recurrent) +
               size_t(chunk) * (Scratch::bytes + sizeof(Input) + 4ull * ((cap + 3) / 4 + 16 * 33 * 258)) +
               size_t(mtp ? 11 : 10) * (2048ull * cap + 256ull * ((cap + 3) / 4)) + 3 * MiB;
    }
    Engine(DeviceModel &m, int capacity, int batch, bool useGraph, bool mtp = false, int phaseRows = 2)
        : model(m), cap(capacity), chunk(batch), stride((cap + 3) / 4), chunks(std::min(33, (cap + 63) / 64)),
          graph(useGraph) {
        CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        size_t reclaimed = model.overlayBytes > 210 * MiB ? model.overlayBytes - 210 * MiB : 0;
        require(phaseRows == 2 || phaseRows == 8, "invalid phase scratch");
        decodeRows = phaseRows;
        if (reclaimed) {
            require(!mtp && reclaimed == stripBytes(cap, chunk), "phase workspace size");
            strip.borrowed = true;
            strip.data = model.poolBase + model.poolSize + 210 * MiB;
            strip.size = reclaimed;
        }
        require(!model.kvBytes || (!mtp && model.kvBytes == kvfifo::Layout(cap).layer * kvfifo::count),
                "KV pool shape");
        mem.alloc(bytes(cap, chunk, mtp) - model.kvBytes - reclaimed +
                  (reclaimed ? stripBytes(cap, decodeRows) : 0));
        stage.alloc(chunk * sizeof(Input) + 256, true);
        state = mem.get<Recurrent>(1);
        Arena &pre = reclaimed ? strip : mem;
        work->alloc(pre, chunk);
        if (reclaimed) {
            single.alloc(mem, decodeRows);
            altPartial = mem.get<float>(decodeRows * 16 * chunks * 258);
            altScores = mem.get<float>(decodeRows * stride);
        }
        groups = mem.get<Groups>(1);
        top = mem.get<MaxPair>(256);
        tokens = mem.get<Input>(chunk);
        pinned = stage.get<Input>(chunk);
        logits = mem.get<float>(248320);
        partial = pre.get<float>(chunk * 16 * chunks * 258);
        scores = pre.get<float>(chunk * stride);
        for (int l = 0; l < (mtp ? 11 : 10); l++) {
            half *storage = model.kvBytes && l >= kvfifo::first
                                ? (half *)(model.poolBase + model.poolSize + model.overlayBytes +
                                           kvfifo::Layout(cap).before(l))
                                : mem.get<half>(cap * 1024ull);
            cache[l] = {storage, mem.get<half>(stride * 128ull), state->tail[l]};
        }
        reset();
    }
    void sync() { CHECK(cudaStreamSynchronize(s)); }
    int greedy(C x) {
        maximum<false><<<256, 256, 0, s>>>(x, top);
        maximum<true><<<1, 256, 0, s>>>(x, top);
        MaxPair value;
        CHECK(cudaMemcpyAsync(&value, top, sizeof(value), cudaMemcpyDeviceToHost, s));
        sync();
        require(value.id >= 0 && value.id < 248320 && std::isfinite(value.value), "invalid argmax");
        return value.id;
    }
    void reset() {
        alternateState = false;
        CHECK(cudaMemsetAsync(state, 0, sizeof(*state), s));
        sync();
    }
    ~Engine() {
        for (auto kv : graphs)
            cudaGraphExecDestroy(kv.second);
        if (prefillSelector)
            cudaStreamDestroy(prefillSelector);
        if (scoresReady)
            cudaEventDestroy(scoresReady);
        if (selectionReady)
            cudaEventDestroy(selectionReady);
        if (side)
            cudaStreamDestroy(side);
        if (measureStart)
            cudaEventDestroy(measureStart);
        if (measureEnd)
            cudaEventDestroy(measureEnd);
        if (forkEvent)
            cudaEventDestroy(forkEvent);
        if (joinEvent)
            cudaEventDestroy(joinEvent);
        cudaStreamDestroy(s);
    }
    const Tensor &get(const string &n) {
        auto it = model.file.a.tensors.find(n);
        require(it != model.file.a.tensors.end(), "missing " + n);
        return it->second;
    }
    void gather(const vector<int> &ids, int begin, int count) {
        Range r("ngram gather");
        gatherRows(ids, begin, count, pinned);
    }
    void gatherRows(const vector<int> &ids, int begin, int count, Input *dest) const {
        auto &f = model.file;
        const Byte *data = f.table->host;
#ifdef QRAFT_DYNAMIC35
        if (pleStore) {
            if (pleStore->direct()) {
                pleStore->gather(ids, begin, count, dest);
                data = nullptr;
            } else
                data = pleStore->data();
        }
#endif
        for (int t = 0; t < count; t++) {
            int i = begin + t, tok = ids.at(i);
            require(tok >= 0 && tok < 248320, "token id");
            auto &row = dest[t];
            row.pos = i;
#ifdef QRAFT_DYNAMIC35
            row.reserved = 0;
            row.token = model.tokenBase + size_t(embedBytes) * tok;
            if (!data) continue;
#else
            memcpy(row.token, f.embed->host + size_t(embedBytes) * tok, embedBytes);
#endif
            auto rows = f.hash(tok, i ? ids[i - 1] : 248044, i > 1 ? ids[i - 2] : 248044);
            for (int j = 0; j < 16; j++)
                memcpy(row.ple + pleRowBytes * j, data + size_t(pleRowBytes) * rows[j], pleRowBytes);
        }
    }
    bool packedMixer(const string &name, int b, C delta = nullptr) {
        const auto &down = get(name + "down_inject.weight");
        const auto &up = get(name + "up.weight");
        if (down.type != Q8 || down.cols != 8192 || down.rows != 260 || down.planes != 1 ||
            up.type != Q8 || up.cols != 256 || up.rows != 8192 || up.planes != 1)
            return false;
        auto &a = *work;
        C normWeight = get(name + "norm.weight").fp();
#ifdef QRAFT_REUSE_PREFILL
        if (reusePrefill && !tailStep && sweptLayer >= 0 && groupedPrompt(b) && foldMixer) {
            auto packed = reinterpret_cast<float4 *>(a.normalized);
            // Injection consumes the low record before down overwrites it.
            if (delta)
                packed_norm::injectPacked<1><<<b,256,0,s>>>(a.res,delta,a.lo,normWeight,packed);
            else
                packed_norm::normalize<false><<<b,256,0,s>>>(a.res,normWeight,packed,nullptr);
            reuse_prefill::mix(s,b,down.gpu,up.gpu,a.normalized,a.lo,a.routed,a.input);
            return true;
        }
#endif
        if (delta)
            packed_norm::applyInjected(s,b,a.res,delta,normWeight,down.gpu,up.gpu,
                                       a.normalized,a.lo,a.routed,a.input);
        else if (foldMixer)
            packed_norm::applyFolded(s,b,a.res,normWeight,down.gpu,up.gpu,a.normalized,a.lo,a.routed,a.input);
        else
            packed_norm::apply(s,b,a.res,normWeight,down.gpu,up.gpu,a.normalized,a.lo,a.routed,a.gate,a.input);
        return true;
    }
    void hc(const string &name, int b, bool final = false, bool post = false, bool ffn = false) {
        Range range("residual mixing");
        auto &a = *work;
        if (blockHc && verifyOutput && decoding && !final && blockWidth(b)) {
            auto weight = get(name + "norm.weight").fp();
            auto down = get(name + "down_inject.weight").gpu;
            if (post && laneMixer) {
                auto vec = reinterpret_cast<float4 *>(a.gate);
                if (tileNorm)
                    injectTile<true,true,true><<<dim3(4, b), 256, 0, s>>>(
                        a.res, a.output, a.lo, weight, a.normalized, vec);
                else
                    injectPack<<<dim3(4, b), 256, 0, s>>>(a.res, a.output, a.lo, weight, a.normalized, vec);
                if (b >= 4)
                    laneHC<5,8,13,2><<<dim3(65,b/2),256,0,s>>>(down,down,vec,a.lo);
                else
                    laneHC<5,8,13><<<dim3(65,b),128,0,s>>>(down,down,vec,a.lo);
            } else if (post && hcVectors && b >= 4) {
                auto vec = reinterpret_cast<float4 *>(a.gate);
                injectPack<<<dim3(4, b), 256, 0, s>>>(a.res, a.output, a.lo, weight, a.normalized, vec);
                if (multiRow && b == 8)
                    downVector<16, 1, 2><<<dim3(65, 4), 256, 0, s>>>(down, vec, a.lo);
                else if (multiRow && b == 6)
                    downVector<16, 1, 1, 13><<<dim3(65, 6), 128, 0, s>>>(down, vec, a.lo);
                else
                    downVector<16, 1><<<dim3(65, b), 128, 0, s>>>(down, vec, a.lo);
            } else {
                if (post)
                    blockInjectNorm<<<dim3(4, b), 256, 0, s>>>(a.res, a.output, a.lo, weight, a.normalized);
                else
                    norm<<<4 * b, 256, 0, s>>>(a.res, weight, a.normalized, 2048, 4);
                wideDown<260><<<dim3(130, b), 64, 0, s>>>(down, a.normalized, a.lo);
            }
            auto &up = get(name + "up.weight");
            if (blockHc == 1) {
                linear(s, up, a.lo, a.gate, b, nullptr, false, 260);
                mix<<<dim3(8, b), 256, 0, s>>>(a.normalized, a.gate, a.input);
            } else {
                // a.gate is free after HC down. Keep a.input intact for feature
                // taps, indexing, routing and cold experts on the side stream.
                if (mixedPanel(b) && (!ffn || (vectorGate && b >= 4))) {
                    switch (b) {
                        case 2: return launchMixRows<2, 1, 1, 128, true>(s, up.gpu, a.lo, a.normalized, a.input, b, a.gate);
                        case 3: return launchMixRows<3, 1, 1, 128, true>(s, up.gpu, a.lo, a.normalized, a.input, b, a.gate);
                        case 6: return launchMixRows<6, 1, 1, 64, true>(s, up.gpu, a.lo, a.normalized, a.input, b, a.gate);
                        case 4: blockMix<4, true><<<256, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input, a.gate); return;
                        case 8: blockMix<8, true><<<512, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input, a.gate); return;
                    }
                }
                if (mixBatch && !laneUp && b == 2)
                    launchMixRows<2, 1, 1>(s, up.gpu, a.lo, a.normalized, a.input, b);
                else if (mixBatch && b == 3)
                    launchMixRows<3, 1, 1>(s, up.gpu, a.lo, a.normalized, a.input, b);
                else if (mixBatch && b == 6)
                    launchMixRows<6, 1, 1, 64>(s, up.gpu, a.lo, a.normalized, a.input, b);
                else if (b == 3)
                    blockMix<4, false, 3><<<256, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input);
                else if (b == 6)
                    blockMix<8, false, 6><<<512, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input);
                else if (laneUp && ffn) {
                    // The HC down projection has consumed its packed input on s.
                    if (b == 2)
                        blockMix<2, true><<<128, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input, a.gate);
                    if (b == 4)
                        blockMix<4, true><<<256, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input, a.gate);
                    if (b == 8)
                        blockMix<8, true><<<512, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input, a.gate);
                } else if (b == 2)
                    blockMix<2><<<128, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input);
                else if (b == 4)
                    blockMix<4><<<256, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input);
                else if (b == 8)
                    blockMix<8><<<512, 128, 0, s>>>(up.gpu, a.lo, a.normalized, a.input);
            }
            return;
        }
        if (post && fuseMixer) {
            // An even number of deferred injections per target step restores
            // the original pointers before the next graph or prefill phase.
            F low = a.lo + (alternateMixer ? -260 : 260);
            if (laneMixer)
                teamDown<4, 4, 64, false, 4, true>
                    <<<65, 256, 67584, s>>>(get(name + "down_inject.weight").gpu, a.res, a.output, a.lo,
                                            get(name + "norm.weight").fp(), a.gate, a.normalized, low);
            else if (vecMixer)
                teamDown<4, 4, 64, false, 4>
                    <<<65, 256, 67584, s>>>(get(name + "down_inject.weight").gpu, a.res, a.output, a.lo,
                                            get(name + "norm.weight").fp(), a.gate, a.normalized, low);
            else
                teamDown<4, 4, 64><<<65, 1024, 67584, s>>>(get(name + "down_inject.weight").gpu, a.res,
                                                           a.output, a.lo, get(name + "norm.weight").fp(),
                                                           a.gate, a.normalized, low);
            std::swap(a.gate, a.res);
            a.lo = low;
            alternateMixer = !alternateMixer;
            if (mixBatch && pairedMix && b == 1 && decoding)
                launchMixRows<1, 2, 1>(s, get(name + "up.weight").gpu, a.lo, a.normalized, a.input, b);
            else if (pairedMix)
                parallelMix<2, 2>
                    <<<1024, 128, 0, s>>>(get(name + "up.weight").gpu, a.lo, a.normalized, a.input);
            else if (warpMix)
                mixWarp<<<512, 128, 0, s>>>(get(name + "up.weight").gpu, a.lo, a.normalized, a.input);
            else
                hcMix<<<2048, 128, 0, s>>>(get(name + "up.weight").gpu, a.lo, a.normalized, a.input);
            return;
        }
        if (packNorm && !post && !final && groupedPrompt(b) && packedMixer(name,b))
            return;
        if (post && warmMixer)
            injectNorm<<<281, 256, 0, s>>>(a.res, a.output, a.lo, get(name + "norm.weight").fp(), a.normalized,
                                           get(name + "down_inject.weight").gpu, (unsigned *)a.gate);
        else if (post)
            injectNorm<<<4, 256, 0, s>>>(a.res, a.output, a.lo, get(name + "norm.weight").fp(), a.normalized);
        else
            norm<<<4 * b, 256, 0, s>>>(a.res, get(name + "norm.weight").fp(), a.normalized, 2048, 4);
        if (fusedHc && b == 1) {
            if (wide && !final)
                wideDown<260><<<130, 64, 0, s>>>(get(name + "down_inject.weight").gpu, a.normalized, a.lo);
            else if (final)
                hcDown<256><<<128, 64, 0, s>>>(get(name + "down.weight").gpu, a.normalized, a.lo);
            else
                hcDown<260><<<130, 64, 0, s>>>(get(name + "down_inject.weight").gpu, a.normalized, a.lo);
            hcMix<<<2048, 128, 0, s>>>(get(name + "up.weight").gpu, a.lo, a.normalized, a.input);
            return;
        }
        const auto &down = get(name + (final ? "down.weight" : "down_inject.weight"));
        const auto &up = get(name + "up.weight");
        const bool group = !final && groupedPrompt(b) &&
            down.type == Q8 && down.cols == 8192 && down.rows == 260 && down.planes == 1 &&
            up.type == Q8 && up.cols == 256 && up.rows == 8192 && up.planes == 1;
        // The preceding weighted sum on s has released routed (16384 floats per position).
        if (group)
            zipProjection<8192,4,4,8,2,5,1>(s, down.gpu, a.normalized, a.lo, a.routed, 260, b);
        else
            linear(s, down, a.normalized, a.lo, b);
        activate<<<b, 256, 0, s>>>(a.lo, final ? 256 : 260);
        // Keep the four trailing injection values live in each 260-float row.
        if (group && foldQ8)
            prompt_fold::project<256,260,16,2,4,4,false,3>(s, up.gpu, a.lo, a.gate, a.routed, 8192, b);
        else if (group)
            zipProjection<256,4,4,16,2,4,4,false,260>(s, up.gpu, a.lo, a.gate, a.routed, 8192, b);
        else
            linear(s, up, a.lo, a.gate, b, nullptr, false, final ? 256 : 260);
        mix<<<dim3(8, b), 256, 0, s>>>(a.normalized, a.gate, a.input);
    }
    bool pleBatch = false, mixBatch = false;
    void ple(int b) {
        Range range("PLE");
        auto &a = *work;
        auto &key = get("blk.1.ple_key.weight");
        auto &value = get("blk.1.ple_value.weight");
        if (pleBatch && decoding && b > 1 && blockWidth(b)) {
            projectPle(s, key, a.ngram, a.x, b);
            projectPle(s, value, a.ngram, a.output, b);
        } else {
            linear(s, key, a.ngram, a.x, b);
            linear(s, value, a.ngram, a.output, b);
        }
        pleGate<<<4 * b, 256, 0, s>>>(a.res, a.x, a.output, get("blk.1.ple_norm_key.weight").fp(),
                                      get("blk.1.ple_norm_query.weight").fp(),
                                      get("blk.1.ple_norm_conv.weight").fp(), a.normalized);
        if (journal && b > 1)
            recordProjection(journal->ple, a.normalized, b * 8192);
        convolution<3>
            <<<32, 256, 0, s>>>(a.normalized, a.res, state->ple, get("blk.1.ple_conv1d.weight").gpu, b);
    }
    // The previous layer's weighted sum has consumed routed[] on s. The next
    // FFN writes it only after these projections. Use at most 4096 of its
    // 16384 floats per position, with no extra resident allocation.
    bool packNorm = false, foldMixer = false, injectMixer = false;
    bool foldQ8 = false;
    bool zipQ8 = false, residualQ8 = false, narrowQ8 = false, q8Pairs = false;
    bool streamNarrow = false;
    bool groupedPrompt(int b) const {
        return residualQ8 && !decoding && prefill.packed && (b == 256 || b == 240);
    }
#ifdef QRAFT_CAPTURE_Q8
    capture_q8::Window probe;
#elif defined(QRAFT_CAPTURE_SELECTION)
    capture_selection::Window probe;
#endif
#if defined(QRAFT_CAPTURE_Q8) || defined(QRAFT_CAPTURE_SELECTION)
    bool observeWindow = false;
#endif
    void attentionProjection(const Tensor &w, C input, F output, int b) {
        if (zipQ8 && !decoding && prefill.packed && (b == 256 || b == 240) &&
            w.type == Q8 && w.planes == 1) {
            if (w.cols == 2048 && (w.rows == 12288 || w.rows == 8192)) {
                if (q8Pairs)
                    return pair_words::project(s, w.gpu, input, output, work->routed, w.rows, b);
                if (parityPrompt)
                    signed_fold::project<2048>(s, w.gpu, input, output, work->routed, w.rows, b);
                else if (signedPrompt)
                    byte_q8::project<2048>(s, w.gpu, input, output, work->routed, w.rows, b);
                else
                    zipProjection<2048, 4, 4, 16, 4, 3, 4>(s, w.gpu, input, output, work->routed, w.rows, b);
#ifdef QRAFT_CAPTURE_Q8
                if (probe.layer>=0) probe.save(s,w,work->routed,output);
#endif
                return;
            }
            if (w.cols == 4096 && w.rows == 2048) {
                if (parityPrompt)
                    signed_fold::project<4096>(s, w.gpu, input, output, work->routed, w.rows, b);
                else if (signedPrompt)
                    byte_q8::project<4096>(s, w.gpu, input, output, work->routed, w.rows, b);
                else
                    zipProjection<4096, 4, 4, 16, 4, 3, 4>(s, w.gpu, input, output, work->routed, w.rows, b);
#ifdef QRAFT_CAPTURE_Q8
                if (probe.layer>=0 && probe.layer%4==2) probe.save(s,w,work->routed,output);
#endif
                return;
            }
        }
        linear(s, w, input, output, b);
    }
    bool packedOutput(const Tensor &w, int b) const {
        return packOutput && rowQ8 && decoding && verifyOutput && prefill.verifyScratch &&
               prefill.packed && prefill.panels && blockWidth(b) &&
               w.type == Q8 && w.cols == 4096 && w.rows == 2048 && w.planes == 1;
    }
    void projectOutput(const Tensor &w, C input, F output, int b) {
        if (special && decoding && b == 1 && w.type == Q8) {
            outputProjection<<<512, 128, 0, s>>>(w.gpu, input, output);
            return;
        }
        auto buf = prefill.verifyScratch;
        if (rowQ8 && decoding && verifyOutput && buf && prefill.packed && blockWidth(b) &&
            w.type == Q8 && w.cols == 4096 && w.rows == 2048 && w.planes == 1) {
            // Widths 3 and 4 normally go through linear. Use exactly its
            // panel and verifier shapes when the producer staged the input.
            if (input == reinterpret_cast<C>(buf)) {
                if (b == 3) {
                    panelQ8<4096, 3, 1, 4><<<512, 128, 0, s>>>(w.gpu, buf, output, 2048);
                    return;
                }
                if (b == 4) {
                    verifyMatrix<4096, 4><<<512, 128, 0, s>>>(w.gpu, buf, output, 2048);
                    return;
                }
            }
            switch (b) {
                case 2: return launchOutput<2,1,2,4,128>(s,w.gpu,input,output,buf);
                case 6: return launchOutput<6,2,6,2,64>(s,w.gpu,input,output,buf);
                case 8: return launchOutput<8,2,8,4,64>(s,w.gpu,input,output,buf);
            }
        }
        attentionProjection(w, input, output, b);
    }
#ifdef QRAFT_CAPTURE_NARROW
    capture_narrow::Probe narrowProbe;
#endif
#ifdef QRAFT_CAPTURE_GATE
    gate_sample::Probe gateProbe;
#endif
    void gdn(const string &n, int l, int b) {
        Range range("DeltaNet");
        auto &a = *work;
        bool direct = directJournal && journal && b > 1;
        F raw = direct ? journal->x[l] : a.x;
        F beta = direct ? journal->beta[l] : a.ba;
#ifdef QRAFT_DYNAMIC5M
        require(prefill.packed, "dense Q6 requires packed GDN");
        B projection = get(n+"attn_qkv_gate.weight").gpu;
        if (promptGdnQ6 && !decoding && b == 256) {
            dense_six::prompt256(s,projection,a.input,raw,a.routed);
        } else if (panelGdnQ6 && mixedPanel(b)) {
            // hc_attn_ wrote both layouts. Leave a.input intact for beta.
            auto x = reinterpret_cast<const float4 *>(a.gate);
            switch (b) {
            case 2: dense_six::panel<2,2>(s,projection,x,raw); break;
            case 3: dense_six::panel<3,2>(s,projection,x,raw); break;
            case 4: dense_six::panel<4,2>(s,projection,x,raw); break;
            case 6: dense_six::panel<6,4>(s,projection,x,raw); break;
            case 8: dense_six::panel<8,4>(s,projection,x,raw); break;
            default: require(false,"unsupported GDN panel width");
            }
        } else {
            dense_six::launch(s,projection,a.input,raw,a.routed,b);
        }
        linear(s,get(n+"ssm_beta_alpha.weight"),a.input,beta,b);
#else
        if (narrowQ8 && decoding && b == 1 && fusedHc && prefill.packed &&
            canJoin(get(n + "attn_qkv_gate.weight"), 12288) && canJoin(get(n + "ssm_beta_alpha.weight"), 64)) {
            B main = get(n + "attn_qkv_gate.weight").gpu, side = get(n + "ssm_beta_alpha.weight").gpu;
            if (streamNarrow)
                stream_narrow::streamGdn<2><<<1544,128,0,s>>>(main,side,a.input,a.x,nullptr,a.ba,nullptr);
            else
                narrowInput<1,2,4,true,true><<<1544,128,0,s>>>(main,side,a.input,a.x,nullptr,a.ba);
        } else if (fusedHc && b == 1)
            gdnInput<<<3088, 128, 0, s>>>(get(n + "attn_qkv_gate.weight").gpu,
                                          get(n + "ssm_beta_alpha.weight").gpu, a.input, a.x, a.ba);
        else if (jointPanels && decoding && prefill.packed && blockWidth(b) &&
                 canJoin(get(n + "attn_qkv_gate.weight"), 12288) && canJoin(get(n + "ssm_beta_alpha.weight"), 64)) {
            bool ready = mixedPanel(b);
            JointInputs joint = {get(n + "attn_qkv_gate.weight").gpu,
                                       get(n + "ssm_beta_alpha.weight").gpu, nullptr, raw, beta, nullptr};
            if (streamNarrow && ready && b==2)
                stream_narrow::streamPair<2,false><<<1544,128,0,s>>>(joint,reinterpret_cast<const float4 *>(a.gate));
            else
                projectTogether<false>(s, joint, ready ? a.gate : a.input, b,
                                       ready ? reinterpret_cast<float4 *>(a.gate) : prefill.verifyScratch, finishPanel, rowQ8);
        } else {
            const auto &w = get(n + "attn_qkv_gate.weight");
#ifdef QRAFT_REUSE_PREFILL
            // The mixer panel in routed is dead until the FFN. Restore
            // all positions before convolution and recurrent processing.
            if (reusePrefill && !tailStep && l == 0 && sweptLayer == 0 && b == 256 &&
                groupedPrompt(b) && zipQ8 && canJoin(w, 12288))
                reuse_prefill::first(s,w.gpu,a.input,raw,a.routed);
            else
#endif
                attentionProjection(w, a.input, raw, b);
            linear(s, get(n + "ssm_beta_alpha.weight"), a.input, beta, b);
        }
#endif
#ifdef QRAFT_CAPTURE_NARROW
        if (decoding && b<=2) {
            require(narrowQ8 && (b==1 || mixedPanel(b)), "capture expects the v147 projection producer");
            // GDN indexes only the three recurrent blocks per group.
            narrowProbe.stage(s,l+l/3,b,b==1 ? a.input : a.gate,raw,beta);
        }
#endif
        if (journal && b > 1 && !direct) {
            recordProjection(journal->x[l], a.x, b * 12288);
            recordProjection(journal->beta[l], a.ba, b * 64);
        }
        F prepared = a.x;
        const bool prompt = promptTaps && !decoding && !journal && b == 256;
        const bool packedDelta = prompt && groupDelta && laneDelta;
        if (prompt) {
            // Attention partials are idle in GDN. The following FFN can
            // reclaim the buffer only after updateDelta consumes this chunk.
            constexpr int history = 3 * 8192;
            require(partial && chunk >= b && size_t(chunk) * 16 * chunks * 258 >= size_t(b) * 12288 + history,
                    "insufficient prompt tap scratch");
            prepared = partial;
            F before = prepared + b * 12288;
            recordProjection(before, state->conv[l], history);
            // The projection stays immutable, including the output gate.
            // One thread owns each pair of beta/decay entries in place.
            C kernel = get(n + "ssm_conv1d.weight").fp();
            C decay = get(n + "ssm_a").fp();
            C bias = get(n + "ssm_dt.bias").fp();
            if (packedDelta)
                lane_delta::producer<4, false, false><<<dim3(64, b), 128, 0, s>>>(
                    raw, before, state->conv[l], kernel, decay, bias, prepared, a.ba);
            else
                prepareJournal<<<dim3(64, b), 128, 0, s>>>(
                    raw, a.ba, before, state->conv[l], kernel, decay, bias, prepared, a.ba);
        } else if (direct) {
            prepareFromJournal(n, l, b);
        } else if (oneStep && decoding && b == 1) {
            prepareOne<<<64, 128, 0, s>>>(a.x, a.ba, state->conv[l], get(n + "ssm_conv1d.weight").fp(),
                                          get(n + "ssm_a").fp(), get(n + "ssm_dt.bias").fp());
        } else {
            convolution<1><<<32, 256, 0, s>>>(a.x, a.x, state->conv[l], get(n + "ssm_conv1d.weight").gpu, b);
            prepare<<<dim3(32, b), 128, 0, s>>>(a.x, a.ba, get(n + "ssm_a").fp(), get(n + "ssm_dt.bias").fp());
        }
        if (packedDelta) {
            // Same 32,768 threads and row ownership for both full-chunk grids.
            int threads = laneDelta64 ? 64 : 128;
            lane_delta::reader<4, false, 8><<<32768 / threads, threads, 0, s>>>(
                prepared, a.ba, state->state[l], a.z, b);
        } else
            updateDelta(l, prepared, a.ba, a.z, b, b > 1);
        auto &out = get(n + "ssm_out.weight");
        bool packed = packedOutput(out, b);
        F dst = packed ? reinterpret_cast<F>(prefill.verifyScratch) : a.z;
        if (packed)
            gated<true><<<32 * b, 128, 0, s>>>(a.z, raw, get(n + "ssm_norm.weight").fp(), dst);
        else
            gated<><<<32 * b, 128, 0, s>>>(a.z, raw, get(n + "ssm_norm.weight").fp());
        projectOutput(out, dst, a.output, b);
    }
    void qsa(const string &n, int l, int b) {
        auto &a = *work;
        Cache c = cache[l];
        bool compactKVRows = decoding && model.kvBytes && l >= kvfifo::first;
        if (compactKVRows)
            c.kv = (half *)(kvLocal(l) - (kvWindow - kvfifo::pages(l, splitPages)) * kvfifo::page);
        // The order statistic uses one CTA at decode. Compute it beside the
        // independent Q/K/V projections. Join before any selected ID is read.
        bool multi = blockOverlap && verifyOutput && decoding && b >= 2 && b <= 8;
        bool overlap = side && (b == 1 || multi) && cap >= 2052 && blockSelect;
        bool selectPrompt = prefillSelector && !decoding && b == 256 && blockSelect && cap >= 2052;
        {
            Range range("QSA indexing");
            bool joint = special && decoding && b == 1 && cap >= 2052 &&
                         get(n + "indexer.k_proj.weight").type == BF &&
                         get(n + "indexer.q_proj.weight").type == BF;
            if (joint)
                indexProjection<<<320, 64, 0, s>>>(get(n + "indexer.k_proj.weight").gpu,
                                                   get(n + "indexer.q_proj.weight").gpu, a.input, a.ik, a.iq);
            else
                linear(s, get(n + "indexer.k_proj.weight"), a.input, a.ik, b);
            if (journal && b > 1)
                recordProjection(journal->key[l], a.ik, b * 128);
            if (!prepIndex || cap < 2052)
                pool<<<1, 128, 0, s>>>(tokens, a.ik, get(n + "indexer.k_norm.weight").fp(), c, b);
            if (cap >= 2052) {
                if (!joint)
                    linear(s, get(n + "indexer.q_proj.weight"), a.input, a.iq, b);
                if (prepIndex)
                    prepareIndex<<<4 * b + (b + 3) / 4, 128, 0, s>>>(
                        tokens, a.iq, get(n + "indexer.q_norm.weight").fp(), a.ik,
                        get(n + "indexer.k_norm.weight").fp(), c, b);
                else
                    indexQuery<<<4 * b, 128, 0, s>>>(tokens, a.iq, get(n + "indexer.q_norm.weight").fp());
                if (indexProbes)
                    copyIndexProbes<<<b, 512, 0, s>>>(tokens, a.iq, indexProbes, probePrompt, l);
                if (quadIndex && scorePanel && groupScores && !decoding && b == 256)
                    indexPanel<16, 4, 2, 0, 1>
                        <<<dim3(16, 128), 128, 0, s>>>(tokens, a.iq, c, scores, stride, b);
                else if (scorePanel && groupScores && b >= 16)
                    indexPanel<16, 2, 2, 0, 1>
                        <<<dim3(16, (b + 1) / 2), 128, 0, s>>>(tokens, a.iq, c, scores, stride, b);
                else if (scorePanel && groupScores && verifyOutput && decoding && b >= 2 && b <= 8) {
                    if (b == 3)
                        indexPanel<16, 4, 1, 0><<<dim3(128, 3), 128, 0, s>>>(tokens, a.iq, c, scores, stride, b);
                    else if (b == 4)
                        indexPanel<16, 2, 2, 0><<<dim3(128, 2), 128, 0, s>>>(tokens, a.iq, c, scores, stride, b);
                    else
                        indexPanel<16, 2, 2, 0, 1>
                            <<<dim3(512, (b + 1) / 2), 128, 0, s>>>(tokens, a.iq, c, scores, stride, b);
                } else if (groupScores && verifyOutput && decoding && b >= 2 && b <= 8)
                    scoreGroups<16, 2>
                        <<<dim3(1024, (b + 1) / 2), 128, 0, s>>>(tokens, a.iq, c, scores, stride, b);
                else if (groupScores && b >= 16)
                    scoreGroups<8, 2><<<dim3(64, (b + 1) / 2), 128, 0, s>>>(tokens, a.iq, c, scores, stride, b);
                else if (bins && decoding && b == 1 && stride <= 74 * 512)
                    scoreGroups<16, 1, true>
                        <<<1024, 128, 0, s>>>(tokens, a.iq, c, scores, stride, 1, (BlockFilter *)groups);
                else if (groupScores && decoding && b == 1)
                    scoreGroups<16, 1><<<1024, 128, 0, s>>>(tokens, a.iq, c, scores, stride, 1);
                else if (queryReuse && decoding && b == 1)
                    decodeScores<<<1024, 128, 0, s>>>(tokens, a.iq, c, scores);
                else if (scoreTiles && b >= 16)
                    scoreTile<4><<<dim3(64, (b + 3) / 4), 128, 0, s>>>(tokens, a.iq, c, scores, stride, b);
                else
                    score<<<dim3(std::min(1024, (stride + 3) / 4), b), 128, 0, s>>>(tokens, a.iq, c, scores,
                                                                                    stride);
                if (selectPrompt) {
                    // Q/K/V and rope neither read the selected IDs nor write scores.
                    CHECK(cudaEventRecord(scoresReady, s));
                    CHECK(cudaStreamWaitEvent(prefillSelector, scoresReady));
                    parallelSelect<<<b, 512, 0, prefillSelector>>>(tokens, scores, stride, a.sel);
                    CHECK(cudaEventRecord(selectionReady, prefillSelector));
                } else if (overlap) {
                    CHECK(cudaEventRecord(forkEvent, s));
                    CHECK(cudaStreamWaitEvent(side, forkEvent));
                    // Grouped prefill scratch is idle during verification. Join the
                    // selector stream before either attention or expert execution.
                    if (pageFilter && decoding && b <= 8 && stride <= 65536 &&
                        (b > 1 || stride > 74 * 512)) {
                        static_assert(8 * sizeof(PageFilter) <= sizeof(Groups));
                        selectPages<19,256>(side,tokens,scores,stride,a.sel,b,
                                            reinterpret_cast<PageFilter *>(groups));
                    } else if (filter && decoding && b == 1 && stride <= 74 * 512) {
                        static_assert(sizeof(BlockFilter) <= sizeof(Groups));
                        if (slim)
                            compactSelect<true, true>(side, tokens, scores, stride, a.sel,
                                                      (BlockFilter *)groups);
                        else if (bins)
                            compactSelect<true>(side, tokens, scores, stride, a.sel, (BlockFilter *)groups);
                        else
                            compactSelect(side, tokens, scores, stride, a.sel, (BlockFilter *)groups);
                    } else if (regSelect && stride <= 37888)
                        registerSelect<37><<<b, 1024, 0, side>>>(tokens, scores, stride, a.sel);
                    else
                        parallelSelect<<<b, 512, 0, side>>>(tokens, scores, stride, a.sel);
                    if (compactKVRows) {
                        if (pageAudit)
                            recordPages<<<b, 512, 0, side>>>(pageAudit + (l - kvfifo::first) * 4096 * 512,
                                                             a.sel, model.directory + 4 * l + 3);
                        kvfifo::resolvePages(side, kvTable(l), a.sel, b, multi, kvfifo::pages(l, splitPages),
                                             kvWindow, touches(l));
                        kvfifo::fill<<<64, 256, 0, side>>>(kvTable(l), (const uint4 *)kvBacking(l),
                                                           (uint4 *)kvLocal(l));
                    }
                    CHECK(cudaEventRecord(joinEvent, side));
                } else if (promptFilter && blockSelect && !decoding && b == 256 && stride <= 65536) {
                    // The split has not started. Reuse the first 1 KiB of its
                    // output for fallback counts and consume it on this stream.
                    static_assert(sizeof(short_list::Status) == sizeof(float));
                    auto status = reinterpret_cast<short_list::Status *>(partial);
                    short_list::compact<1><<<b, 512, 0, s>>>(tokens, scores, stride, a.sel, status);
                    parallelSelect<256><<<b, 256, 0, s>>>(tokens, scores, stride, a.sel, status);
                } else if (blockSelect)
                    parallelSelect<<<b, 512, 0, s>>>(tokens, scores, stride, a.sel);
                else
                    selectBlocks<<<b, 256, 0, s>>>(tokens, scores, stride, a.sel, warpSelect);
#ifdef QRAFT_CAPTURE_INDEX
                if (probe.layer>=0 && (probe.layer==3 || probe.layer==19 || probe.layer==39)) {
                    require(!overlap && !selectPrompt && blockSelect && scorePanel && groupScores,
                            "unexpected index dispatch");
                    probe.index(s,tokens,a.iq,c.index,scores,a.sel,stride,b,l);
                }
#endif
                if (compactKVRows && !overlap) {
                    if (pageAudit)
                        recordPages<<<b, 512, 0, s>>>(pageAudit + (l - kvfifo::first) * 4096 * 512,
                                                      a.sel, model.directory + 4 * l + 3);
                    require(b <= 8 && verifyOutput, "compact KV needs single-stream overlap or verification");
                    kvfifo::resolvePages(s, kvTable(l), a.sel, b, true, kvfifo::pages(l, splitPages),
                                         kvWindow, touches(l));
                    kvfifo::fill<<<64, 256, 0, s>>>(kvTable(l), (const uint4 *)kvBacking(l),
                                                    (uint4 *)kvLocal(l));
                }
            }
        }
        Range range("QSA attention");
        if (special && decoding && b == 1 && get(n + "attn_q.weight").type == Q8 &&
            get(n + "attn_k.weight").type == Q8 && get(n + "attn_v.weight").type == Q8) {
            if (narrowQ8 && shareSM && prefill.packed && canJoin(get(n + "attn_q.weight"), 8192) &&
                canJoin(get(n + "attn_k.weight"), 512) && canJoin(get(n + "attn_v.weight"), 512))
                subwarpInput<true,1,4,2,true,false><<<576,128,0,s>>>(
                    {get(n + "attn_q.weight").gpu, get(n + "attn_k.weight").gpu,
                     get(n + "attn_v.weight").gpu, a.x, a.k, a.v}, a.input);
            else if (shareSM)
                qkvProjection<4><<<576, 128, 0, s>>>(get(n + "attn_q.weight").gpu, get(n + "attn_k.weight").gpu,
                                                     get(n + "attn_v.weight").gpu, a.input, a.x, a.k, a.v);
            else
                qkvProjection<1><<<2304, 128, 0, s>>>(get(n + "attn_q.weight").gpu,
                                                      get(n + "attn_k.weight").gpu,
                                                      get(n + "attn_v.weight").gpu, a.input, a.x, a.k, a.v);
        } else if (jointPanels && decoding && prefill.packed && blockWidth(b) &&
                   canJoin(get(n + "attn_q.weight"), 8192) && canJoin(get(n + "attn_k.weight"), 512) &&
                   canJoin(get(n + "attn_v.weight"), 512)) {
            bool ready = mixedPanel(b);
            JointInputs joint = {get(n + "attn_q.weight").gpu, get(n + "attn_k.weight").gpu,
                                      get(n + "attn_v.weight").gpu, a.x, a.k, a.v};
            if (streamNarrow && ready && b==2)
                stream_narrow::streamPair<2,true><<<2304,64,0,s>>>(joint,reinterpret_cast<const float4 *>(a.gate));
            else
                projectTogether<true>(s, joint, ready ? a.gate : a.input, b,
                                       ready ? reinterpret_cast<float4 *>(a.gate) : prefill.verifyScratch, finishPanel, rowQ8);
        } else {
            attentionProjection(get(n + "attn_q.weight"), a.input, a.x, b);
            linear(s, get(n + "attn_k.weight"), a.input, a.k, b);
            linear(s, get(n + "attn_v.weight"), a.input, a.v, b);
        }
#ifdef QRAFT_CAPTURE_NARROW
        if (decoding && b<=2) {
            require(narrowQ8 && (b==1 || mixedPanel(b)), "capture expects the v147 QSA producer");
            // QSA indexes only the attention blocks.
            narrowProbe.stage(s,4*l+3,b,b==1 ? a.input : a.gate,a.x,a.k,a.v);
        }
#endif
        rope<<<dim3(18, b), 256, 0, s>>>(tokens, a.x, a.k, a.v, get(n + "attn_q_norm.weight").fp(),
                                         get(n + "attn_k_norm.weight").fp(), c);
        if (selectPrompt)
            CHECK(cudaStreamWaitEvent(s, selectionReady));
        else if (overlap)
            CHECK(cudaStreamWaitEvent(s, joinEvent));
        if (tileKV && fastAttention && pairValues && !decoding && chunks==33) {
            if (boundedValues)
                value_quads::boundedValues<<<dim3(9, 4, b), 256, 0, s>>>(tokens, a.x, c, a.sel, partial);
            else if (quadValues)
                value_quads::launch<0>(tokens, a.x, c, a.sel, partial, b, s);
            else
                value_pairs::launch<0>(tokens, a.x, c, a.sel, partial, b, s);
        } else if (tileKV && fastAttention && eightHeads)
            attendTile<8, false, 4, 4>
                <<<dim3(chunks, 2, b), 256, 0, s>>>(tokens, a.x, c, a.sel, partial, chunks);
        else if (tileKV && fastAttention)
            attendTile<4, false, 16, 1>
                <<<dim3(chunks, 4, b), 256, 0, s>>>(tokens, a.x, c, a.sel, partial, chunks);
        else if (gatherKV)
            attendTile<4, true, 32><<<dim3(chunks, 4, b), 256, 0, s>>>(tokens, a.x, c, a.sel, partial, chunks);
        else if (tileKV)
            attendTile<4><<<dim3(chunks, 4, b), 256, 0, s>>>(tokens, a.x, c, a.sel, partial, chunks);
        else
            attend<<<dim3(chunks, 16, b), 256, 0, s>>>(tokens, a.x, c, a.sel, partial, chunks);
#if defined(QRAFT_CAPTURE_SELECTION) && !defined(QRAFT_CAPTURE_INDEX)
        if (probe.layer>=0) probe.save(s,tokens,a.sel,b,l);
#endif
        auto &out = get(n + "attn_output.weight");
        bool packed = packedOutput(out, b);
        F dst = packed ? reinterpret_cast<F>(prefill.verifyScratch) : a.z;
        if (warpCombine && decoding) {
            if (packed)
                combine<true, true><<<dim3(16, b), 256, 0, s>>>(tokens, a.x, partial, chunks, dst);
            else
                combine<false, true><<<dim3(16, b), 256, 0, s>>>(tokens, a.x, partial, chunks, dst);
        } else if (packed)
            combine<true><<<dim3(16, b), 256, 0, s>>>(tokens, a.x, partial, chunks, dst);
        else
            combine<><<<dim3(16, b), 256, 0, s>>>(tokens, a.x, partial, chunks, dst);
        projectOutput(out, dst, a.output, b);
    }
    bool zipDown = false;
    bool pairRoutes = false, routeWindow = false, fourChunks = false, fusedPanel = false;
    FourGroups *fourGroups = nullptr; // borrowed from attention scratch only inside windowLayer
#ifdef QRAFT_PAIRED_EXPERTS
    enum class PairedExperts { off, down, both };
    PairedExperts pairedExperts = PairedExperts::off;
#endif
    bool sixChunks = false, eightChunks = false, tenChunks = false;
    bool compactDown = false;
    bool quadGate = false, tripleGate = false;
    bool q6Blocks = false;
    bool foldQ6 = false;
    // The activation layout is a contract between both launches. Select
    // on the down tensor even when the gate itself uses Q5_K.
    bool foldedWindow(int downType) const {
        return foldQ6 && quadGate && compactDown && !q6Blocks && downType == Q6K;
    }
    using SixGroups = fusion_window::Six;
    using SixIndex = fusion_window::PanelSchedule<SixGroups>;
    SixGroups *sixGroups = nullptr;
    SixIndex *sixIndex = nullptr;
    quad_routes::Schedule *wideIndex = nullptr;
    triple_gate::Schedule *tripleIndex = nullptr;
    eight_window::G *eightGroups = nullptr;
    eight_window::Schedule *eightIndex = nullptr;
    ten_window::G *tenGroups = nullptr;
    ten_window::Schedule *tenIndex = nullptr;
    size_t fourWindows = 0, sixWindows = 0, eightWindows = 0, tenWindows = 0;
    bool windowBatch(int b) const {
        return routeWindow && (b == 512 || (fourChunks && b == 1024) || (sixChunks && b == 1536) ||
                               (b == 2048 && useEight()) || (b == 2560 && useTen()));
    }
    C stageExpertInputs(const string &n, int b) {
        // Attention and combine are finished on s. Borrow only the first 30 MiB
        // in normal batches, 46 MiB for two chunks, 78 for four, 102 for six.
        // Eight extends into the adjacent, now idle attention scores.
        // Decode has its own smaller strip.
        if (!pairRoutes || decoding || !groupedMode || !prefill.splitTiles || !prefill.promptExperts ||
            !model.hostPacked || (b != 256 && b != 240 && !windowBatch(b)) ||
            size_t(chunk)*16*chunks*258 < (b == 512 ? WindowGateFloats : GateStageFloats))
            return nullptr;
        const auto &gate = get(n + "ffn_gate_exps.weight");
        const auto &up = get(n + "ffn_up_exps.weight");
        if (gate.type != up.type || (gate.type != Q4K && gate.type != Q5K && gate.type != Q6K
#ifdef QRAFT_DYNAMIC5S
            && gate.type != IQ4XS
#endif
            ) ||
            gate.cols != 2048 || up.cols != 2048 || gate.rows != 512 || up.rows != 512 ||
            gate.planes != 256 || up.planes != 256)
            return nullptr;
        if (b == 2560) {
            require(tenGroups && tenIndex && fusedPanel && quadGate && compactDown &&
                        work->routed == partial && useTen(), "ten-chunk activation storage");
            ten_window::group<<<1,32,0,s>>>(tenGroups,tenIndex);
            stageGateWindow(s,tenGroups,work->input,partial,false);
        } else if (b == 2048) {
            require(eightGroups && eightIndex && fusedPanel && quadGate && compactDown &&
                        work->routed == partial && useEight(), "eight-chunk activation storage");
            eight_window::group<<<1,32,0,s>>>(eightGroups,eightIndex);
#ifdef QRAFT_PAIRED_EXPERTS
            // The folded gate stages its own panel from the same input.
            // activateExperts is the immediate consumer on this stream.
            if (pairedExperts == PairedExperts::both) return partial;
#endif
            stageGateWindow(s,eightGroups,work->input,partial,false);
        } else if (b == 1536) {
            require(sixGroups && sixIndex && fusedPanel &&
                        size_t(chunk)*16*chunks*258 >= SixGroups::longRows*2048*4,
                    "six-chunk activation storage");
            if (quadGate) {
                require(wideIndex && compactDown, "missing quad gate schedule");
                if (tripleGate) {
                    require(tripleIndex && !foldQ6, "missing triple gate schedule or incompatible layout");
                    triple_gate::group<<<1,32,0,s>>>(sixGroups,tripleIndex);
                } else
                    quad_routes::group<<<1,32,0,s>>>(sixGroups,wideIndex);
            } else {
                fusion_window::compact<<<1,32,0,s>>>(sixGroups,sixIndex);
            }
            stageGateWindow(s,sixGroups,work->input,partial,false);
        } else if (b == 1024) {
            require(fourGroups && size_t(chunk)*16*chunks*258 >= (FourGroups::longRows+256)*2048*4,
                    "four-chunk activation storage");
            if (fusedPanel) {
                // The shared expert first needs act after the routed down product.
                static_assert(sizeof(fusion_window::Index) <= 1024*4096*sizeof(float));
                fusion_window::compact<<<1,32,0,s>>>(
                    fourGroups,reinterpret_cast<fusion_window::Index *>(work->act));
            }
            stageGateWindow(s,fourGroups,work->input,partial,fusedPanel || gate.type == Q5K);
        } else if (b == 512)
            stageGateWindow(s,groups,work->input,partial,gate.type == Q5K);
        else if (gate.type == Q4K)
            stageGateRows<true,false>(s,groups,work->input,partial);
        else
            stageGateRows<true,true>(s,groups,work->input,partial);
        return partial;
    }
    void expert(const string &name, int b, F x, F y, C up = nullptr, C panel = nullptr,
                bool activated = false) {
        const bool down = activated || up != nullptr;
        Tensor a = get(name);
        int layer = std::stoi(name.substr(4));
        require(!model.hostPacked || (groupedMode && b >= 64 && prefill.splitTiles && !decoding),
                "packed prefill needs split expert matrices");
        // The recurrent or attention projection in work->x is dead by the FFN.
        // Keep the original in-place activation for every non-zipped path.
        const bool zipped = down && zipDown && !decoding && groupedMode &&
                            (b == 256 || b == 240 || windowBatch(b)) &&
                            prefill.splitTiles && prefill.promptExperts && model.hostPacked &&
                            a.cols == 512 && a.rows == 2048 &&
                            (a.type == Q5K || (a.type == Q6K && model.hostSix && model.signedSix));
        if (activated)
            require(fusedPanel && (fourGroups || sixGroups || eightGroups || tenGroups) && zipped && x == work->x, "expected activated panel");
        if (down && !zipped)
            swiglu<<<16 * b, 256, 0, s>>>(x, up);
        auto groupedProduct = [&] {
#ifdef QRAFT_DYNAMIC5
            if (!down && a.type == rawGateType) {
#ifdef QRAFT_DYNAMIC5S
                if (panel && b <= 256)
                    return iqXsPanel(s,groups,a.gpu,panel,y);
#endif
                // The final partial window uses ordinary, unzipped rows.
                require(b <= 512 && !decoding && (layer >= model.hostLayers || sweptLayer == layer), "raw gate tail shape");
                gemv<rawGateType><<<dim3(128,b,8),128,0,s>>>(a.gpu,x,y,2048,512,rawGateStride,work->chosen,8,false,2048);
                return;
            }
#endif
            if (tenGroups) {
                require(b == 2560 && windowBatch(b) && activated && zipped && tenIndex && !decoding,
                        "unsupported ten-chunk down product");
                if (a.type == Q5K)
                    return ten_window::down<Q5K>(s,tenGroups,&tenIndex->base,a.gpu,x,y);
                return ten_window::down<Q6K>(s,tenGroups,&tenIndex->base,a.gpu,x,y);
            }
            if (eightGroups) {
                require(b == 2048 && windowBatch(b) && activated && zipped && eightIndex && !decoding,
                        "unsupported eight-chunk down product");
                if (a.type == Q5K)
                    return eight_window::down<Q5K>(s,eightGroups,&eightIndex->base,a.gpu,x,y);
#ifdef QRAFT_PAIRED_EXPERTS
                if (pairedExperts != PairedExperts::off) {
                    require(a.type==Q6K && model.hostSix && model.signedSix, "paired down needs signed Q6_K");
                    return six_pair::apply<2>(eightGroups,&eightIndex->base,a.gpu,x,y,s);
                }
#endif
                return eight_window::down<Q6K>(s,eightGroups,&eightIndex->base,a.gpu,x,y);
            }
            if (sixGroups) {
                require(b == 1536 && windowBatch(b) && activated && zipped && !decoding,
                        "unsupported six-chunk down product");
                if (compactDown) {
                    require(sixIndex && (a.type == Q5K || a.type == Q6K), "missing compact down inputs");
                    if (a.type == Q5K)
                        return compact_down::apply<Q5K>(s,sixGroups,sixIndex,a.gpu,x,y);
                    if (foldedWindow(a.type))
                        return compact_down::apply<Q6K,4,3,true>(s,sixGroups,sixIndex,a.gpu,x,y);
                    if (q6Blocks)
                        return compact_down::apply<Q6K,4,4>(s,sixGroups,sixIndex,a.gpu,x,y);
                    return compact_down::apply<Q6K>(s,sixGroups,sixIndex,a.gpu,x,y);
                }
                if (a.type == Q5K)
                    return launchActivatedDown<Q5K>(s,sixGroups,a.gpu,x,y,b);
                return launchActivatedDown<Q6K>(s,sixGroups,a.gpu,x,y,b);
            }
            if (fourGroups) {
                require(b == 1024 && windowBatch(b) && !decoding && (panel || zipped),
                        "unsupported four-chunk expert shape");
                if (panel) {
                    if (a.type == Q4K)
                        return projectGateRows<Q4K>(s,fourGroups,a.gpu,x,panel,y,b);
                    return projectGateRows<Q5K>(s,fourGroups,a.gpu,x,panel,y,b);
                }
                if (activated) {
                    if (a.type == Q5K)
                        return launchActivatedDown<Q5K>(s,fourGroups,a.gpu,x,y,b);
                    return launchActivatedDown<Q6K>(s,fourGroups,a.gpu,x,y,b);
                }
                if (a.type == Q5K)
                    return launchZippedDown<Q5K>(s,fourGroups,a.gpu,x,up,work->x,y,b);
                return launchZippedDown<Q6K>(s,fourGroups,a.gpu,x,up,work->x,y,b);
            }
            if (panel) {
                if (a.type == Q4K)
                    return projectGateRows<Q4K>(s,groups,a.gpu,x,panel,y,b);
                return projectGateRows<Q5K>(s,groups,a.gpu,x,panel,y,b);
            }
            if (!zipped)
                return launchGrouped(s, groups, a, x, y, b, down, model.hostPacked, model.hostSix, model.signedSix);
            if (a.type == Q5K)
                launchZippedDown<Q5K>(s, groups, a.gpu, x, up, work->x, y, b);
            else
                launchZippedDown<Q6K>(s, groups, a.gpu, x, up, work->x, y, b);
        };
        if (decoding || sweptLayer == layer) {
            int plane = down ? 2 : name.find("ffn_up") == string::npos ? 0 : 1;
            Bank bank = decoding ? live[layer] : model.banks[layer];
            a.gpu = (decoding ? bank.base : sweptBase) + bank.offset(plane, decoding ? bank.slots : 256);
            if (groupedMode && b >= 64)
                groupedProduct();
            else
                linear(s, a, x, y, b, work->chosen, down);
            return;
        }
        if (prefill.gather && b <= 8 && std::stoi(name.substr(4)) < model.hostLayers) {
            int words = int(a.bytes / (256 * 16));
            require(prefill.staging && a.bytes % (256 * 16) == 0, "expert gather");
            gatherExperts<<<dim3(80, b * 8), 128, 0, s>>>((const uint4 *)a.gpu, (uint4 *)prefill.staging,
                                                          work->chosen, words);
            a.gpu = prefill.staging;
            linear(s, a, x, y, b, work->chosen, down, 0, true);
            return;
        }
        if (prefill.staging && b >= 64 && std::stoi(name.substr(4)) < model.hostLayers) {
            require(a.bytes <= 210 * MiB, "expert stage");
            CHECK(cudaMemcpyAsync(prefill.staging, a.gpu, a.bytes, cudaMemcpyHostToDevice, s));
            a.gpu = prefill.staging;
        }
        if (groupedMode && b >= 64 && a.type != Q8)
            groupedProduct();
        else
            linear(s, a, x, y, b, work->chosen, down);
    }
    void activateExperts(const string &n, C panel) {
        // stageExpertInputs checked both projection shapes and their common
        // packed format. They must be resident together for this dispatch.
        auto &a = *work;
        const auto &gate = get(n + "ffn_gate_exps.weight");
        const auto &up = get(n + "ffn_up_exps.weight");
        const auto &down = get(n + "ffn_down_exps.weight");
        int layer = std::stoi(n.substr(4));
        require(!decoding && (fourGroups || sixGroups || eightGroups || tenGroups) && panel && zipDown && down.cols == 512 &&
                    down.rows == 2048 && down.planes == 256 &&
                    (down.type == Q5K || (down.type == Q6K && model.hostSix && model.signedSix)),
                "unsupported fused panel");
        B first = gate.gpu, second = up.gpu;
        if (sweptLayer == layer) {
            first = sweptBase;
            second = sweptBase + model.banks[layer].offset(1,256);
        } else
            require(layer >= model.hostLayers, "missing fused expert bank");
#ifdef QRAFT_DYNAMIC5
        if (gate.type == rawGateType) {
            require(!foldedWindow(down.type) && !tenGroups, "unsupported Q6 activation order");
            if (eightGroups) return rawSixWindow(s,eightGroups,first,second,a.input,partial,a.x);
            if (sixGroups) return rawSixWindow(s,sixGroups,first,second,a.input,partial,a.x);
            return rawSixWindow(s,fourGroups,first,second,a.input,partial,a.x);
        }
#endif
        if (tenGroups) {
            require(panel == partial && tenIndex, "missing staged ten-chunk inputs");
            if (gate.type == Q4K)
                return ten_window::gate<Q4K>(s,tenGroups,tenIndex,first,second,a.input,partial,a.x);
            return ten_window::gate<Q5K>(s,tenGroups,tenIndex,first,second,a.input,partial,a.x);
        }
        if (eightGroups) {
            require(panel == partial && eightIndex, "missing staged eight-chunk inputs");
#ifdef QRAFT_PAIRED_EXPERTS
            if (pairedExperts == PairedExperts::both) {
                if (gate.type == Q4K)
                    return folded_gate::apply<Q4K,2>(eightGroups,eightIndex,first,second,a.input,partial,a.x,s);
                return folded_gate::apply<Q5K,2>(eightGroups,eightIndex,first,second,a.input,partial,a.x,s);
            }
#endif
            if (gate.type == Q4K)
                return eight_window::gate<Q4K>(s,eightGroups,eightIndex,first,second,a.input,partial,a.x);
            return eight_window::gate<Q5K>(s,eightGroups,eightIndex,first,second,a.input,partial,a.x);
        }
        if (sixGroups) {
            require(panel == partial && sixIndex, "missing staged six-chunk inputs");
            if (quadGate) {
                require(wideIndex, "missing quad gate inputs");
                if (tripleGate) {
                    if (gate.type == Q4K)
                        return triple_gate::apply<Q4K,2>(s,sixGroups,tripleIndex,first,second,a.input,partial,a.x);
                    return triple_gate::apply<Q5K,2>(s,sixGroups,tripleIndex,first,second,a.input,partial,a.x);
                }
                if (foldedWindow(down.type)) {
                    if (gate.type == Q4K)
                        return quad_routes::apply<Q4K,4,true>(s,sixGroups,wideIndex,first,second,a.input,partial,a.x);
                    return quad_routes::apply<Q5K,4,true>(s,sixGroups,wideIndex,first,second,a.input,partial,a.x);
                }
                if (gate.type == Q4K)
                    return quad_routes::apply<Q4K>(s,sixGroups,wideIndex,first,second,a.input,partial,a.x);
                return quad_routes::apply<Q5K>(s,sixGroups,wideIndex,first,second,a.input,partial,a.x);
            }
            if (gate.type == Q4K)
                return fusion_window::delayed<Q4K>(s,sixGroups,sixIndex,first,second,a.input,partial,a.x);
            return fusion_window::delayed<Q5K>(s,sixGroups,sixIndex,first,second,a.input,partial,a.x);
        }
        auto *idx = reinterpret_cast<const fusion_window::Index *>(a.act);
        if (gate.type == Q4K)
            fusion_window::project<Q4K,true,true>(s,fourGroups,idx,first,second,a.input,panel,a.x);
        else
            fusion_window::project<Q5K,true,true>(s,fourGroups,idx,first,second,a.input,panel,a.x);
    }
    void moe(const string &n, int b) {
        auto &a = *work;
        const bool batchRoute = blockRouter && decoding && b > 1;
        const bool scalarRoute = singleOverlap && decoding && b == 1;
        require(!scalarRoute || (combined && jointExpert && overlapDown), "single fill needs fused scalar experts");
        const bool splitFill = overlapDown && (batchRoute || scalarRoute);
#ifdef QRAFT_DYNAMIC5
        // Cold Q4/Q5 kernels assume affine headers. For raw Q6 keep
        // the split plane fill and use the complete peer table.
        const bool partition = coldGates && batchRoute && get(n + "ffn_gate_exps.weight").type != rawGateType;
#else
        const bool partition = coldGates && batchRoute;
#endif
#ifdef QRAFT_DYNAMIC5M
        const bool projectCold = overlapColdDown && partition;
        require(!projectCold || (coldGates == 2 && panelDownEnabled && multiRow),
                "cold down requires partitioned panel verification");
#else
        constexpr bool projectCold = false;
#endif
        require(!partition || (splitFill && maskRoutes && quadRoutes && groupThree && byteGate &&
                               verifyPairs && codes && b <= 8), "cold gates require masked verifier groups");
        require(!splitFill || (side && model.hostSix && bankLayout && dualGate && verifyDown && verifyPairs &&
                              !pooled && fusedExperts && bankMode), "split bank requires dual verifier");
        {
            Range range("MoE routing");
            if (batchRoute)
                require(bankMode && verifyPairs && fusedExperts && b <= 8, "batched routing configuration");
            if (fusedExperts && decoding && (b == 1 || batchRoute)) {
                if (get(n + "ffn_gate_inp.weight").type == BF)
                    compactDot<<<dim3(129, b), 64, 0, s>>>(get(n + "ffn_gate_inp.weight").gpu,
                                                           get(n + "ffn_gate_inp_shexp.weight").gpu, a.input,
                                                           a.router, a.sg);
                else if (routePanelEnabled)
                    launchRoutePanel(s, get(n + "ffn_gate_inp.weight").gpu, get(n + "ffn_gate_inp_shexp.weight").gpu,
                                     a.input, a.router, a.sg, b);
                else
                    routerDot<<<dim3(129, b), 64, 0, s>>>(get(n + "ffn_gate_inp.weight").gpu,
                                                          get(n + "ffn_gate_inp_shexp.weight").gpu, a.input,
                                                          a.router, a.sg);
                if (b == 1) {
                    if (shortKeys)
                        poolRoute<true><<<1, 256, 0, s>>>(a.router, a.chosen, a.coeff, model.directory,
                                                          std::stoi(n.substr(4)), decay);
                    else if (pooled)
                        poolRoute<<<1, 256, 0, s>>>(a.router, a.chosen, a.coeff, model.directory,
                                                    std::stoi(n.substr(4)), decay);
                    else if (special)
                        warpRouter<<<1, 32, 0, s>>>(a.router, a.chosen, a.coeff);
                    else
                        routerPick<<<1, 256, 0, s>>>(a.router, a.chosen, a.coeff);
                }
            } else {
                linear(s, get(n + "ffn_gate_inp.weight"), a.input, a.router, b);
                route<<<b, 256, 0, s>>>(a.router, a.chosen, a.coeff);
            }
            if (promptRoutes && !decoding)
                logPromptRoutes<<<(b * 8 + 255) / 256, 256, 0, s>>>(tokens, a.chosen, promptRoutes,
                                                                   std::stoi(n.substr(4)), promptLength, b);
            if (locality && b == 1) {
                int l = std::stoi(n.substr(4));
                recordRouting<<<1, 512, 0, s>>>(locality, a.chosen, a.sel, tokens, l);
            }
            if (bankMode) {
                int l = std::stoi(n.substr(4));
                Directory *d = model.directory + l;
                if (decoding) {
                    require(b <= 8 && b * 8 <= live[l].slots, "verification exceeds resident slots");
                    Byte *audit = expertAudit ? expertAudit + l * 4096 * 8 : nullptr;
                    if (verifyPairs && b > 1) {
                        require(!pooled && verifyOutput && bankLayout &&
                                    (!codes || (quadRoutes && !vectorExperts && verifyDown && relocate)),
                                "verification pair layout");
                        if (batchRoute) {
                            require(!vectorExperts && verifyDown, "block routing needs paired down");
                            auto peer = reinterpret_cast<int *>(a.up);
                            // With three positions a selected expert occurs at most three times.
                            // The quad descriptor already names its third position twice.
                            const bool largerGroups = b >= 4 || (groupThree && b == 3);
                            if (phaseHeat) {
                                require(partition && rowAging, "phase heat requires partitioned row aging");
                                float rate = float(std::pow(.999, b));
                                if (largerGroups)
                                    lookupPhaseBank<true, true><<<1, 256, 0, s>>>(
                                        d, a.chosen, rate, b * 8, peer, a.router, a.coeff, audit, phaseHeat + 256 * l);
                                else
                                    lookupPhaseBank<true><<<1, 256, 0, s>>>(
                                        d, a.chosen, rate, b * 8, peer, a.router, a.coeff, audit, phaseHeat + 256 * l);
                            } else if (partition && rowAging) {
                                // Partition still records the original cold slots and every peer.
                                // Only the heat update changes. Scalar calls already credit once.
                                const float retention = float(std::pow(.999, b));
                                if (largerGroups)
                                    lookupBank<true, true, true, true, true, true><<<1, 256, 0, s>>>(
                                        d, a.chosen, retention, b * 8, peer, a.router, a.coeff, audit);
                                else
                                    lookupBank<true, false, true, true, true, true><<<1, 256, 0, s>>>(
                                        d, a.chosen, retention, b * 8, peer, a.router, a.coeff, audit);
                            } else if (partition) {
                                if (largerGroups)
                                    lookupBank<true, true, true, true, false, true><<<1, 256, 0, s>>>(
                                        d, a.chosen, decay, b * 8, peer, a.router, a.coeff, audit);
                                else
                                    lookupBank<true, false, true, true, false, true><<<1, 256, 0, s>>>(
                                        d, a.chosen, decay, b * 8, peer, a.router, a.coeff, audit);
                            } else if (rowAging) {
                                // Age by processed rows. Credit each fetched or resident expert
                                // once per group. A scalar lookup already has those semantics.
                                const float retention = float(std::pow(.999, b));
                                if (largerGroups)
                                    lookupBank<true, true, true, true, true><<<1, 256, 0, s>>>(
                                        d, a.chosen, retention, b * 8, peer, a.router, a.coeff, audit);
                                else
                                    lookupBank<true, false, true, true, true><<<1, 256, 0, s>>>(
                                        d, a.chosen, retention, b * 8, peer, a.router, a.coeff, audit);
                            } else if (maskRoutes && quadRoutes && largerGroups)
                                lookupBank<true, true, true, true><<<1, 256, 0, s>>>(
                                    d, a.chosen, decay, b * 8, peer, a.router, a.coeff, audit);
                            else if (maskRoutes)
                                lookupBank<true, false, true, true><<<1, 256, 0, s>>>(
                                    d, a.chosen, decay, b * 8, peer, a.router, a.coeff, audit);
                            else if (quadRoutes && b >= 4)
                                lookupBank<true, true, true><<<1, 256, 0, s>>>(d, a.chosen, decay, b * 8, peer,
                                                                               a.router, a.coeff, audit);
                            else
                                lookupBank<true, false, true><<<1, 256, 0, s>>>(d, a.chosen, decay, b * 8, peer,
                                                                                a.router, a.coeff, audit);
                        } else if (quadRoutes && b >= 4) {
                            require(!vectorExperts && verifyDown, "four-way expert layout");
                            lookupBank<true, true>
                                <<<1, 256, 0, s>>>(d, a.chosen, decay, b * 8, reinterpret_cast<int *>(a.up));
                        } else
                            lookupBank<true>
                                <<<1, 256, 0, s>>>(d, a.chosen, decay, b * 8, reinterpret_cast<int *>(a.up));
                    } else if (phaseHeat) {
                        require(b == 1 && !pooled, "phase heat scalar path");
                        lookupPhaseBank<false><<<1, 256, 0, s>>>(
                            d, a.chosen, decay, 8, nullptr, nullptr, nullptr, audit, phaseHeat + 256 * l);
                    } else if (!pooled)
                        lookupBank<<<1, 256, 0, s>>>(d, a.chosen, decay, b * 8, nullptr, nullptr, nullptr,
                                                     audit);
                    if (bankLayout) {
                        require(b == 1 || (verifyOutput && !pooled && (verifyPairs || !codes) && jointExpert &&
                                           combined && fusedExperts && oneStep),
                                "packed verification requires per-layer fused banks");
                        if (partition) {
                            CHECK(cudaEventRecord(forkEvent, s));
                            CHECK(cudaStreamWaitEvent(side, forkEvent));
                            const auto peer = reinterpret_cast<const int *>(a.up);
                            launchColdGate(coldGates, side, live[l], d, a.input, a.x, peer);
#ifdef QRAFT_DYNAMIC5M
                            if (projectCold)
                                launchColdDown(side, live[l], d, a.x, a.routed, peer);
#endif
                            CHECK(cudaEventRecord(joinEvent, side));
                        } else if (splitFill) {
                            copyPlanes<0><<<dim3(8, 1, 2), 128, 0, s>>>(live[l], d);
                            CHECK(cudaEventRecord(forkEvent, s));
                            CHECK(cudaStreamWaitEvent(side, forkEvent));
                            copyPlanes<2><<<16, 128, 0, side>>>(live[l], d);
                            CHECK(cudaEventRecord(joinEvent, side));
                        } else if (model.hostSix)
                            copyPlanes<0><<<dim3(8, 1, 3), 128, 0, s>>>(live[l], d);
                        else if (model.hostPacked)
                            loadPackedBank<false, true, true>
                                <<<dim3(8, 1, 3), 128, 0, s>>>(live[l], d, false, false, true);
                        else if (codes)
                            loadPackedBank<false, true>
                                <<<dim3(8, 1, 3), 128, 0, s>>>(live[l], d, false, false, true);
                        else if (oneStep)
                            loadPackedBank<<<dim3(8, 1, 3), 128, 0, s>>>(live[l], d, false, false, true);
                        else
                            loadPackedBank<<<dim3(32, 8, 3), 128, 0, s>>>(live[l], d, false);
                    } else
                        fillBank<<<dim3(24, b * 8, 3), 128, 0, s>>>(live[l], d, false);
                } else
                    census<<<(8 * b + 255) / 256, 256, 0, s>>>(d, a.chosen, 8 * b);
            }
            if (tenGroups) {
                require(b == 2560 && windowBatch(b) && groupedMode && prefill.splitTiles && !decoding,
                        "invalid ten-chunk dispatch");
                CHECK(cudaMemsetAsync(tenGroups->count, 0, sizeof(tenGroups->count), s));
                distribute<<<80,256,0,s>>>(tenGroups,a.chosen,8*b);
                scheduleTails<<<1,256,0,s>>>(tenGroups);
            } else if (eightGroups) {
                require(b == 2048 && windowBatch(b) && groupedMode && prefill.splitTiles && !decoding,
                        "invalid eight-chunk dispatch");
                CHECK(cudaMemsetAsync(eightGroups->count, 0, sizeof(eightGroups->count), s));
                distribute<<<64,256,0,s>>>(eightGroups,a.chosen,8*b);
                scheduleTails<<<1,256,0,s>>>(eightGroups);
            } else if (sixGroups) {
                require(b == 1536 && windowBatch(b) && groupedMode && prefill.splitTiles && !decoding,
                        "invalid six-chunk dispatch");
                CHECK(cudaMemsetAsync(sixGroups->count, 0, sizeof(sixGroups->count), s));
                distribute<<<48, 256, 0, s>>>(sixGroups, a.chosen, 8 * b);
                scheduleTails<<<1, 256, 0, s>>>(sixGroups);
            } else if (fourGroups) {
                require(b == 1024 && windowBatch(b) && groupedMode && prefill.splitTiles && !decoding,
                        "invalid four-chunk dispatch");
                CHECK(cudaMemsetAsync(fourGroups->count, 0, sizeof(fourGroups->count), s));
                distribute<<<32, 256, 0, s>>>(fourGroups, a.chosen, 8 * b);
                scheduleTails<<<1, 256, 0, s>>>(fourGroups);
            } else if (groupedMode && b >= 64) {
                CHECK(cudaMemsetAsync(groups->count, 0, sizeof(groups->count), s));
                distribute<<<(8 * b + 255) / 256, 256, 0, s>>>(groups, a.chosen, 8 * b);
                if (prefill.splitTiles)
                    scheduleTails<<<1, 256, 0, s>>>(groups);
                else
                    schedule<<<1, 256, 0, s>>>(groups);
            }
        }
        Range range("MoE execution");
        if (fusedExperts && decoding) {
            auto bank = live[std::stoi(n.substr(4))];
            B g = get(n + "ffn_gate_shexp.weight").gpu, u = get(n + "ffn_up_shexp.weight").gpu;
            B down = get(n + "ffn_down_shexp.weight").gpu;
            if (b > 1 && !batchRoute)
                linear(s, get(n + "ffn_gate_inp_shexp.weight"), a.input, a.sg, b);
            if (bankLayout && b > 1) {
                // lookupBank protects the union of all routes through the block.
                // Each plane is ready before its consumer, including split fills.
                dim3 upGrid(72 * b, 32), downGrid(32 * b, 64);
#ifdef QRAFT_DYNAMIC5
                if (bank.gate == rawGateBytes)
                    rawSixVerify<<<dim3(128,9*b),128,0,s>>>(bank,g,u,a.input,a.x,a.chosen);
                else
#endif
                if (verifyPairs) {
                    // Gate and optional concurrent down use the resident-only table.
                    auto peers = reinterpret_cast<const int *>(a.up) + (partition ? 64 : 0);
                    if (dualGate && codes) {
                        dim3 grid(128, 9 * b);
                        if (byteGate) {
                            require(!laneUp && !laneDown && !warpScales && !sharedGroup && quadRoutes,
                                    "byte gate requires conventional packed routes");
                            if (shortGate && b <= 3) {
                                // Peer descriptors refer to at most b distinct positions.
                                // For Q4_K the first grid row handles the entire shared expert.
                                if (bank.gate == 589824) {
                                    dim3 compact(128, 8*b+1);
                                    if (b == 2)
                                        tiledGate<Q4K,128,8,4,17,2,1,8,2,0,false,true>
                                            <<<compact,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                                    else
                                        tiledGate<Q4K,128,8,4,17,3,1,8,2,1>
                                            <<<compact,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                                } else if (b == 2)
                                    tiledGate<Q5K,128,8,8,17,1,0,8,0,0,false,true>
                                        <<<grid,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                                else
                                    tiledGate<Q5K,128,8,8,17,1,0,8,0,1>
                                        <<<grid,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                            } else if (groupThree && b == 3) {
                                if (bank.gate == 589824)
                                    tiledGate<Q4K,128,8,4,5,1,0,4,2,1>
                                        <<<grid,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                                else
                                    tiledGate<Q5K,128,8,2,5,1,0,4,0,1>
                                        <<<grid,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                            } else if (shiftGate && b >= 4) {
                                dim3 interleaved(128,8*b+(b+1)/2);
                                if (vectorGate) {
                                    // Only the resident and shared experts consume the packed view.
                                    bool ready = mixedPanel(b);
                                    auto buf = ready ? reinterpret_cast<float4 *>(a.gate) : prefill.verifyScratch;
                                    require(buf, "vector gate requires activation scratch");
                                    if (!ready)
                                        packInputs<<<dim3(4,b),128,0,s>>>(a.input,buf,2048,2048);
                                    if (bank.gate == 589824)
                                        tiledGate<Q4K,128,8,8,17,2,2,8,2,0,true,false,true>
                                            <<<interleaved,128,0,s>>>(bank,g,u,(C)buf,a.x,a.chosen,peers,8*b);
                                    else
                                        tiledGate<Q5K,128,8,8,17,2,2,8,0,0,true,false,true>
                                            <<<interleaved,128,0,s>>>(bank,g,u,(C)buf,a.x,a.chosen,peers,8*b);
                                } else if (bank.gate == 589824)
                                    tiledGate<Q4K,128,8,4,17,2,2,8,2>
                                        <<<interleaved,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                                else
                                    tiledGate<Q5K,128,8,2,17,2,2,8>
                                        <<<interleaved,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                            } else if (finishGate && biasGate && bank.gate == 589824) {
                                if (b >= 4)
                                    tiledGate<Q4K,128,8,4,5,2,2,8,2>
                                        <<<dim3(128,8*b+(b+1)/2),128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                                else
                                    tiledGate<Q4K,128,8,4,5,1,0,4,2>
                                        <<<grid,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                            } else if (biasGate && b >= 4) {
                                dim3 interleaved(128,8*b+(b+1)/2);
                                if (bank.gate == 720896)
                                    tiledGate<Q5K,128,8,2,5,2,2,8>
                                        <<<interleaved,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                                else
                                    tiledGate<Q4K,128,8,2,5,2,2,8>
                                        <<<interleaved,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                            } else if (biasGate) {
                                if (bank.gate == 720896)
                                    tiledGate<Q5K,128,8,2,5>
                                        <<<grid,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                                else
                                    tiledGate<Q4K,128,8,2,5>
                                        <<<grid,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                            } else if (interleaveGate && b >= 4) {
                                // One shared CTA band for each pair, then its routed slots.
                                dim3 interleaved(128,8*b+(b+1)/2);
                                if (bank.gate == 720896)
                                    tiledGate<Q5K,128,8,1,3,2,2,8>
                                        <<<interleaved,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                                else
                                    tiledGate<Q4K,128,8,1,3,2,2,8>
                                        <<<interleaved,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen,peers,8*b);
                            } else if (bank.gate == 720896)
                                tiledGate<Q5K,128,8,1,3>
                                    <<<grid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                            else
                                tiledGate<Q4K,128,8,1,3>
                                    <<<grid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                        } else if (laneUp || laneDown) {
                            require(!warpScales && !sharedGroup && verifyDown && quadRoutes &&
                                        (b == 2 || b == 4 || b == 8) && (!laneUp || blockHc == 2),
                                    "lane layout needs vector verifier");
                            auto launch = [&](auto read, auto write) {
                                if (bank.gate == 720896)
                                    dualRoutes<Q5K, false, decltype(read)::value, decltype(write)::value>
                                        <<<grid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b, a.gate);
                                else
                                    dualRoutes<Q4K, false, decltype(read)::value, decltype(write)::value>
                                        <<<grid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b, a.gate);
                            };
                            if (laneUp && laneDown)
                                launch(std::true_type{}, std::true_type{});
                            else if (laneUp)
                                launch(std::true_type{}, std::false_type{});
                            else
                                launch(std::false_type{}, std::true_type{});
                        } else if (warpScales) {
                            if (bank.gate == 720896)
                                dualRoutes<Q5K, true>
                                    <<<grid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                            else
                                dualRoutes<Q4K, true>
                                    <<<grid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                        } else if (bank.gate == 720896)
                            dualRoutes<Q5K>
                                <<<grid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                        else
                            dualRoutes<Q4K>
                                <<<grid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
#ifdef Q4_TEST_GATE_CAPTURE
                        Q4_TEST_GATE_CAPTURE(std::stoi(n.substr(4)), s, bank, g, u, a.input, a.x, a.chosen, peers, b);
#endif
                    } else if (sharedGroup && codes && b >= 4) {
                        dim3 launch(256, 8 * b + b / 4);
                        if (bank.gate == 720896)
                            pairedRoutes<Q5K, false, true, true, true>
                                <<<launch, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                        else
                            pairedRoutes<Q4K, false, true, false, true>
                                <<<launch, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                    } else if (codes && bank.gate == 720896) {
                        pairedRoutes<Q5K, false, true, true>
                            <<<dim3(256, 9 * b), 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                    } else if (quadRoutes && b >= 4) {
                        if (bank.gate == 589824)
                            pairedRoutes<Q4K, false, true><<<dim3(256, 9 * b), 128, 0, s>>>(
                                bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                        else
                            pairedRoutes<Q5K, false, true><<<dim3(256, 9 * b), 128, 0, s>>>(
                                bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                    } else if (vectorExperts) {
                        auto buf = prefill.verifyScratch;
                        require(buf, "missing verify scratch");
                        packInputs<<<dim3(4, b), 128, 0, s>>>(a.input, buf, 2048, 2048);
                        if (bank.gate == 589824)
                            pairedRoutes<Q4K, true><<<dim3(256, 9 * b), 128, 0, s>>>(
                                bank, g, u, a.input, a.x, a.chosen, peers, 8 * b, (C)buf);
                        else
                            pairedRoutes<Q5K, true><<<dim3(256, 9 * b), 128, 0, s>>>(
                                bank, g, u, a.input, a.x, a.chosen, peers, 8 * b, (C)buf);
                    } else if (bank.gate == 589824)
                        pairedRoutes<Q4K>
                            <<<dim3(256, 9 * b), 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                    else
                        pairedRoutes<Q5K>
                            <<<dim3(256, 9 * b), 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen, peers, 8 * b);
                } else if (bank.gate == 589824)
                    upActivation<Q4K, true, 4, false, 4, false, false, true>
                        <<<upGrid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else
                    upActivation<Q5K, true, 4, false, 4, false, false, true>
                        <<<upGrid, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                if (splitFill && !projectCold)
                    CHECK(cudaStreamWaitEvent(s, joinEvent));
#ifdef QRAFT_CAPTURE_GATE
                if (decoding && b == 2) {
                    require(partition && shortGate, "need the v161 paired gate");
                    gateProbe.stage(std::stoi(n.substr(4)), s, bank, g, u, a.input, a.x, a.chosen,
                                    reinterpret_cast<const int *>(a.up) + 64, b);
                }
#endif
                if (verifyDown) {
                    require(verifyPairs, "paired down needs paired routes");
                    auto peers = reinterpret_cast<const int *>(a.up);
                    if (multiRow) {
                        require(codes && quadRoutes && !laneDown && !sharedGroup, "multi-row layout");
                        dim3 grid(128, 9 * b);
                        if (panelDownEnabled) {
                            launchPanelDown(s, bank, down, a.x, a.routed, a.shared, a.chosen,
                                            peers + (projectCold ? 64 : 0), b);
                            if (projectCold)
                                CHECK(cudaStreamWaitEvent(s, joinEvent));
                        } else if (groupThree && b == 3) {
                            if (bank.down == 720896)
                                rowDown<Q5K,128,7,2,5,4,0,2,4,1><<<grid,128,0,s>>>(
                                    bank,down,a.x,a.routed,a.shared,a.chosen,peers,8*b);
                            else
                                rowDown<Q6K,128,5,2,14,4,0,2,4,1><<<grid,128,0,s>>>(
                                    bank,down,a.x,a.routed,a.shared,a.chosen,peers,8*b);
                        } else if (finishDown && bank.down == 720896)
                            rowDown<Q5K,128,7,2,5,4,0,2><<<grid,128,0,s>>>(
                                bank,down,a.x,a.routed,a.shared,a.chosen,peers,8*b);
                        else if (finishDown)
                            rowDown<Q6K,128,5,2,14,4,0,2><<<grid,128,0,s>>>(
                                bank,down,a.x,a.routed,a.shared,a.chosen,peers,8*b);
                        else if (model.signedSix && bank.down == 720896)
                            rowDown<Q5K,128,6,2,5,4,0><<<grid,128,0,s>>>(
                                bank,down,a.x,a.routed,a.shared,a.chosen,peers,8*b);
                        else if (model.signedSix)
                            rowDown<Q6K,128,5,2,14,4,0><<<grid,128,0,s>>>(
                                bank,down,a.x,a.routed,a.shared,a.chosen,peers,8*b);
                        else if (bank.down == 720896)
                            rowDown<Q5K,128,5,2,3,4,0><<<grid,128,0,s>>>(
                                bank,down,a.x,a.routed,a.shared,a.chosen,peers,8*b);
                        else
                            rowDown<Q6K,128,5,2,3,4,0><<<grid,128,0,s>>>(
                                bank,down,a.x,a.routed,a.shared,a.chosen,peers,8*b);
                    } else if (laneDown) {
                        require(dualGate && codes, "lane down needs dual gate");
                        if (bank.down == 720896)
                            pairedDown<Q5K, true, true, true, false, true><<<dim3(512, 9 * b), 128, 0, s>>>(
                                bank, down, a.x, a.routed, a.shared, a.chosen, peers, 8 * b);
                        else
                            pairedDown<Q6K, true, true, false, false, true><<<dim3(512, 9 * b), 128, 0, s>>>(
                                bank, down, a.x, a.routed, a.shared, a.chosen, peers, 8 * b);
                    } else if (sharedGroup && codes && b >= 4) {
                        dim3 launch(512, 8 * b + b / 4);
                        if (bank.down == 720896)
                            pairedDown<Q5K, false, true, true, true><<<launch, 128, 0, s>>>(
                                bank, down, a.x, a.routed, a.shared, a.chosen, peers, 8 * b);
                        else
                            pairedDown<Q6K, false, true, false, true><<<launch, 128, 0, s>>>(
                                bank, down, a.x, a.routed, a.shared, a.chosen, peers, 8 * b);
                    } else if (codes && bank.down == 720896) {
                        pairedDown<Q5K, false, true, true><<<dim3(512, 9 * b), 128, 0, s>>>(
                            bank, down, a.x, a.routed, a.shared, a.chosen, peers, 8 * b);
                    } else if (quadRoutes && b >= 4) {
                        if (bank.down == 720896)
                            pairedDown<Q5K, false, true><<<dim3(512, 9 * b), 128, 0, s>>>(
                                bank, down, a.x, a.routed, a.shared, a.chosen, peers, 8 * b);
                        else
                            pairedDown<Q6K, false, true><<<dim3(512, 9 * b), 128, 0, s>>>(
                                bank, down, a.x, a.routed, a.shared, a.chosen, peers, 8 * b);
                    } else if (vectorExperts) {
                        auto buf = prefill.verifyScratch;
                        packInputs<<<dim3(8, b), 128, 0, s>>>(a.x, buf, 4096, 9216);
                        if (bank.down == 720896)
                            pairedDown<Q5K, true><<<dim3(512, 9 * b), 128, 0, s>>>(
                                bank, down, a.x, a.routed, a.shared, a.chosen, peers, 8 * b, (C)buf);
                        else
                            pairedDown<Q6K, true><<<dim3(512, 9 * b), 128, 0, s>>>(
                                bank, down, a.x, a.routed, a.shared, a.chosen, peers, 8 * b, (C)buf);
                    } else if (bank.down == 720896)
                        pairedDown<Q5K><<<dim3(512, 9 * b), 128, 0, s>>>(bank, down, a.x, a.routed, a.shared,
                                                                         a.chosen, peers, 8 * b);
                    else
                        pairedDown<Q6K><<<dim3(512, 9 * b), 128, 0, s>>>(bank, down, a.x, a.routed, a.shared,
                                                                         a.chosen, peers, 8 * b);
#ifdef Q4_TEST_DOWN_CAPTURE
                    Q4_TEST_DOWN_CAPTURE(std::stoi(n.substr(4)), s, bank, down, a.x, a.routed, a.shared,
                                         a.chosen, peers, b);
#endif
                    weighted<<<dim3(8, b), 256, 0, s>>>(a.routed, a.coeff, a.shared, a.sg, a.output);
                } else if (bank.down == 720896)
                    jointDown<Q5K, 1, false, false, true>
                        <<<downGrid, 288, 0, s>>>(bank, down, a.x, a.output, a.chosen, a.coeff, a.sg);
                else
                    jointDown<Q6K, 1, false, false, true>
                        <<<downGrid, 288, 0, s>>>(bank, down, a.x, a.output, a.chosen, a.coeff, a.sg);
                return;
            }
            if (combined && b == 1) {
#ifdef QRAFT_DYNAMIC5
                if (bank.gate == rawGateBytes)
                    rawSixVerify<<<dim3(128,9),128,0,s>>>(bank,g,u,a.input,a.x,a.chosen);
                else
#endif
                if (singleGateEnabled && bankLayout && codes && !pooled) {
                    if (shortGate && bank.gate == 589824)
                        singleGate<Q4K,128,8,4,20><<<1152,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen);
                    else if (shortGate)
                        singleGate<Q5K,128,8,8,18><<<1152,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen);
                    else if (biasGate && bank.gate == 589824)
                        singleGate<Q4K,128,8,4,5><<<1152,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen);
                    else if (biasGate)
                        singleGate<Q5K,128,8,8,5><<<1152,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen);
                    else if (bank.gate == 589824)
                        singleGate<Q4K,128,8,4,3><<<1152,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen);
                    else
                        singleGate<Q5K,128,8,8,3><<<1152,128,0,s>>>(bank,g,u,a.input,a.x,a.chosen);
                } else if ((pooled || codes) && bank.gate == 589824)
                    upActivation<Q4K, true, 4><<<2304, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else if (codes)
                    upActivation<Q5K, true, 4, false, 4, false, true>
                        <<<2304, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else if (pooled)
                    upActivation<Q5K, true, 4><<<2304, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else if (bankLayout && bank.gate == 589824)
                    upActivation<Q4K, true><<<2304, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else if (bankLayout)
                    upActivation<Q5K, true><<<2304, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else if (bank.gate == 589824)
                    upActivation<Q4K><<<2304, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else
                    upActivation<Q5K><<<2304, 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
            } else {
                if (directKernels && bank.gate == 589824)
                    bankUp<Q4K, true><<<dim3(1152, 2, b), 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else if (directKernels)
                    bankUp<Q5K, true><<<dim3(1152, 2, b), 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else if (bank.gate == 589824)
                    bankUp<Q4K><<<dim3(1152, 2, b), 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                else
                    bankUp<Q5K><<<dim3(1152, 2, b), 128, 0, s>>>(bank, g, u, a.input, a.x, a.chosen);
                bankAct<<<dim3(18, b), 256, 0, s>>>(a.x);
            }
#ifdef QRAFT_CAPTURE_GATE
            if (decoding && b == 1) {
                require(combined && singleGateEnabled && bankLayout && codes && !pooled && shortGate,
                        "need the v161 scalar gate");
                gateProbe.stage(std::stoi(n.substr(4)), s, bank, g, u, a.input, a.x, a.chosen, nullptr, b);
            }
#endif
#ifdef Q4_SCALAR_CAPTURE
            if (combined && b == 1)
                Q4_SCALAR_CAPTURE(std::stoi(n.substr(4)), s, bank, g, u, a.input, a.x, a.chosen, nullptr, b);
#endif
            if (jointExpert && bankLayout && b == 1) {
                if (scalarRoute)
                    CHECK(cudaStreamWaitEvent(s, joinEvent));
                if (codes && bank.down == 720896)
                    jointDown<Q5K, 1, false, true>
                        <<<2048, 288, 0, s>>>(bank, down, a.x, a.output, a.chosen, a.coeff, a.sg);
                else if (bank.down == 720896)
                    jointDown<Q5K, 1><<<2048, 288, 0, s>>>(bank, down, a.x, a.output, a.chosen, a.coeff, a.sg);
                else if (model.signedSix)
                    jointDown<Q6K,1,false,false,false,true><<<2048,288,0,s>>>(bank,down,a.x,a.output,a.chosen,a.coeff,a.sg);
                else if (narrow)
                    jointDown<Q6K, 1><<<2048, 288, 0, s>>>(bank, down, a.x, a.output, a.chosen, a.coeff, a.sg);
                else
                    jointDown<Q6K, 2><<<1024, 576, 0, s>>>(bank, down, a.x, a.output, a.chosen, a.coeff, a.sg);
                return;
            }
            if (bankLayout && bank.down == 720896)
                bankDown<Q5K, true, true><<<4608, 128, 0, s>>>(bank, down, a.x, a.routed, a.shared, a.chosen);
            else if (bankLayout)
                bankDown<Q6K, true, true><<<4608, 128, 0, s>>>(bank, down, a.x, a.routed, a.shared, a.chosen);
            else if (directKernels && bank.down == 720896)
                bankDown<Q5K, true>
                    <<<dim3(4608, b), 128, 0, s>>>(bank, down, a.x, a.routed, a.shared, a.chosen);
            else if (bank.down == 720896)
                bankDown<Q5K><<<dim3(4608, b), 128, 0, s>>>(bank, down, a.x, a.routed, a.shared, a.chosen);
            else
                bankDown<Q6K><<<dim3(4608, b), 128, 0, s>>>(bank, down, a.x, a.routed, a.shared, a.chosen);
            weighted<<<dim3(8, b), 256, 0, s>>>(a.routed, a.coeff, a.shared, a.sg, a.output);
            return;
        }
        C panel = stageExpertInputs(n,b);
        require(!windowBatch(b) || panel, "unsupported window gate layout");
        if ((fourGroups || sixGroups || eightGroups || tenGroups) && fusedPanel) {
            activateExperts(n,panel);
            expert(n + "ffn_down_exps.weight", b, a.x, a.routed, nullptr, nullptr, true);
        } else {
            expert(n + "ffn_gate_exps.weight", b, a.input, a.act, nullptr, panel);
            expert(n + "ffn_up_exps.weight", b, a.input, a.up, nullptr, panel);
            expert(n + "ffn_down_exps.weight", b, a.act, a.routed, a.up);
        }
        linear(s, get(n + "ffn_gate_inp_shexp.weight"), a.input, a.sg, b);
        const auto &sharedGate = get(n + "ffn_gate_shexp.weight");
        const auto &sharedUp = get(n + "ffn_up_shexp.weight");
        const auto &sharedDown = get(n + "ffn_down_shexp.weight");
        const bool group = (groupedPrompt(b) || (windowBatch(b) && !decoding)) &&
            canJoin(sharedGate, 512) && canJoin(sharedUp, 512) &&
            sharedDown.type == Q8 && sharedDown.cols == 512 && sharedDown.rows == 2048 && sharedDown.planes == 1;
#ifdef QRAFT_REUSE_PREFILL
        if (reusePrefill && group && eightGroups && b == 2048 && !decoding) {
            // Both products consume the same panel before activation replaces it.
            auto packed = reinterpret_cast<float4 *>(a.x);
            dim3 grid(8,b/16,4);
            prompt_fold::pack<2048,2048,4><<<dim3(8,b/4),256,0,s>>>(a.input,packed);
            signed_fold::signedFold<2048,4><<<grid,128,0,s>>>(sharedGate.gpu,packed,a.act,512);
            signed_fold::signedFold<2048,4><<<grid,128,0,s>>>(sharedUp.gpu,packed,a.up,512);
            reuse_prefill::activate(s,a.act,a.up,packed);
            zippedPrompt<512,4,4,16,4,3,false,128,true><<<dim3(4,b/16,32),128,0,s>>>(
                sharedDown.gpu,packed,a.shared,2048);
            weighted<<<dim3(8,b),256,0,s>>>(a.routed,a.coeff,a.shared,a.sg,a.output);
            return;
        }
#endif
        // The routed product is still live. Its input scratch x is free on s.
        if (group) {
            auto panel = reinterpret_cast<float4 *>(a.x);
            zipPositions<4,2048><<<dim3(8,b/4),256,0,s>>>(a.input, panel);
            dim3 grid(8, b/16, 4);
            zippedPrompt<2048,4,4,16,4,3,false><<<grid,128,0,s>>>(sharedGate.gpu, panel, a.act, 512);
            zippedPrompt<2048,4,4,16,4,3,false><<<grid,128,0,s>>>(sharedUp.gpu, panel, a.up, 512);
        } else {
            linear(s, sharedGate, a.input, a.act, b);
            linear(s, sharedUp, a.input, a.up, b);
        }
        swiglu<<<2 * b, 256, 0, s>>>(a.act, a.up);
        if (group && foldQ8)
            prompt_fold::project<512,512,16,4,3,4,true,2>(s, sharedDown.gpu, a.act, a.shared, a.x, 2048, b);
        else if (group)
            zipProjection<512,4,4,16,4,3,4,false,512,128,true>(s, sharedDown.gpu, a.act, a.shared, a.x, 2048, b);
        else
            linear(s, sharedDown, a.act, a.shared, b);
        weighted<<<dim3(8, b), 256, 0, s>>>(a.routed, a.coeff, a.shared, a.sg, a.output);
    }
    void layerInput(const string &n, int l, int b, bool defer) {
        auto &a = *work;
        if (l == 1)
            ple(b);
        hc(n + "hc_attn_", b, false, defer && l >= 2);
        if (features && mixedTaps && l >= 20 && l <= 36 && l % 4 == 0)
            traceMixed<<<dim3(8, b), 256, 0, s>>>(tokens, a.input, (l - 20) / 4, features, featureOrigin,
                                                  featureRows);
        if (l % 4 == 3 || l == 40)
            qsa(n, l / 4, b);
        else
            gdn(n, l - l / 4, b);
        if (injectMixer && !defer && packNorm && foldMixer && groupedPrompt(b)) {
            Range range("residual mixing");
            // Fall through to ordinary injection when the product shapes differ.
            if (packedMixer(n + "hc_ffn_",b,a.output))
                return;
        }
        if (!defer)
            inject<<<dim3(32, b), 256, 0, s>>>(a.res, a.output, a.lo);
        hc(n + "hc_ffn_", b, false, defer, true);
    }
    void layer(int l, int b) {
        if (laneMixer)
            require(decoding && (b == 1 || blockWidth(b)), "unsupported lane mixer width");
        auto n = "blk." + std::to_string(l) + ".";
        auto &a = *work;
        bool defer = wide && decoding && (b == 1 || (blockHc && verifyOutput && blockWidth(b)));
        layerInput(n,l,b,defer);
        moe(n, b);
        if (!defer || l == 0 || l == 39)
            inject<<<dim3(32, b), 256, 0, s>>>(a.res, a.output, a.lo);
        if (features && !mixedTaps && l >= 19 && l <= 35 && l % 4 == 3)
            traceFeatures<<<dim3(8, b), 256, 0, s>>>(tokens, a.res, a.output, a.lo, defer, (l - 19) / 4,
                                                     features);
    }
    // Attention and recurrence consume each 256-token chunk in order.
    // Only the independent experts see the combined 512, 1024, 1536, 2048 or 2560 positions.
    template<int Parts> void windowLayer(int l, F extra) {
        static_assert(Parts == 2 || Parts == 4 || Parts == 6 || Parts == 8 || Parts == 10);
        constexpr int b = 256, batch = Parts*b;
        constexpr bool large = Parts >= 4;
        auto n = "blk." + std::to_string(l) + ".";
        require(l >= 2 && l < 40 && work == &scratch && !decoding && !laneMixer &&
                    !alternateMixer && !journal && chunk == b && chunks == 33,
                "unexpected prefill window state");
        Input *saved = tokens;
        // Outside the FFN the upper half of routed[] is free. The Q8
        // transpose for HC down at most fills the first 8192 floats per
        // position. A pair keeps its token records in shared[].
        F res[Parts] = {scratch.res, scratch.routed + b*8192};
        if constexpr (large) {
            require(extra, "missing extra residuals");
            for (int i = 2; i < Parts; ++i)
                res[i] = extra + (i-2)*b*8192;
            static_assert(((Parts-2)*8192 + Parts*2048)*b*sizeof(float) ==
                          (Parts==10 ? tenRecordsOffset : Parts==8 ? eightWindowBytes : Parts==6 ? sixWindowBytes : fourWindowBytes));
        }
        // No PLE expansion uses up or act after layer one. Save the token
        // records in up and the mixer coefficients in act for large windows.
        auto records = Parts==10 ? tenRecords(extra) :
                       reinterpret_cast<Input *>(large ? scratch.up : scratch.shared);
        // Eight token records per position span up and the first MiB
        // of act. Keep the coefficients above that range through inject.
        // Ten chunks park records in extra. Keep the mixer at the top of act.
        constexpr int shift = Parts == 10 ? 4096-10*260 : Parts == 8 ? 1024 : 0;
        static_assert(Parts == 10 || Parts*sizeof(Input) <= (large ? 4096+shift : 2048)*sizeof(float));
        static_assert(shift+Parts*260 <= 4096);
        F mixer = scratch.act + b*shift;
        static_assert(2*2048 == 4096);
        Scratch halfWork = scratch;
        F inputs = large ? extra + (Parts-2)*b*8192 : scratch.up;
        for (int i = 0; i < Parts; ++i) {
            tokens = records + b*i;
            halfWork.res = res[i];
            halfWork.input = inputs + i*b*2048;
            halfWork.lo = mixer + i*b*260;
            work = &halfWork;
#ifdef QRAFT_CAPTURE_Q8
            probe.layer = observeWindow && !i && l<=15 ? l : -1;
#elif defined(QRAFT_CAPTURE_SELECTION)
            probe.layer = observeWindow && !i && l%4==3 ? l : -1;
#endif
            layerInput(n,l,b,false);
#if defined(QRAFT_CAPTURE_Q8) || defined(QRAFT_CAPTURE_SELECTION)
            probe.layer = -1;
#endif
        }
        // Attention no longer reads partial on this stream. Retain the
        // original 12 MiB x allocation for 512-position down activation.
        static_assert((WindowLongRows + 256)*512*4 <= 12288*b);
        Arena loan;
        loan.data = reinterpret_cast<Byte *>(partial);
        loan.size = size_t(b)*16*chunks*258*sizeof(float);
        loan.borrowed = true;
        Scratch ff{};
        if constexpr (Parts == 10) {
            require(useTen() && sixChunks && fusedPanel && compactDown && quadGate &&
                        !tripleGate && !foldQ6 && !q6Blocks, "unsupported ten-chunk layout");
            constexpr int panel = ten_window::G::longRows*2048*4;
            constexpr int activation = (ten_window::G::longRows+256)*512*4;
            static_assert(batch*(16384+512) <= panel && batch*4096 <= activation);
            require(partial+b*16*chunks*258 == scores, "noncontiguous attention loan");
            loan.size += size_t(b)*stride*sizeof(float);
            ff.routed = loan.get<float>(panel);
            tenGroups = loan.get<ten_window::G>(1);
            tenIndex = loan.get<ten_window::Schedule>(1);
            // The ten inputs and eight extra residuals end before records.
            // Input projection has finished. The active mixer and the second
            // residual must survive gate, down, shared output and injection.
            require(inputs+batch*2048 == reinterpret_cast<F>(records) &&
                        scratch.normalized+activation <= mixer && mixer+batch*260 == scratch.routed &&
                        scratch.up+b*4096 == scratch.act, "ten-chunk scratch bounds");
            ff.x = scratch.normalized;
            ff.act = ff.routed + batch*16384;
            ff.output = ff.x;
            ff.up = ff.x + batch*2048;
        } else if constexpr (Parts == 8) {
            require(useEight() && sixChunks && fusedPanel && compactDown && quadGate &&
                        !tripleGate && !foldQ6 && !q6Blocks, "unsupported eight-chunk layout");
            // Attention is complete on s. Extend the 133 MiB partial
            // region into its adjacent score arena to fit the 134 MiB
            // gate panel and the schedule. Down occupies the first 128
            // MiB, followed by 4 MiB for the shared expert gate.
            constexpr int panel = eight_window::G::longRows*2048*4;
            constexpr int activation = (eight_window::G::longRows+256)*512*4;
            static_assert(batch*(16384+512) <= panel && batch*4096 <= activation);
            require(partial+b*16*chunks*258 == scores, "noncontiguous attention loan");
            loan.size += size_t(b)*stride*sizeof(float);
            ff.routed = loan.get<float>(panel);
            eightGroups = loan.get<eight_window::G>(1);
            eightIndex = loan.get<eight_window::Schedule>(1);
            // The normalized input through coeff is dead after layerInput.
            // Keep records (up), mixer (act) and the second residual (routed)
            // live. Shared transpose and output may reuse the activation
            // only after the routed down read on this same stream.
            require(scratch.normalized+activation <= scratch.up && scratch.up+b*4096 == scratch.act &&
                    scratch.act+b*4096 == scratch.routed, "eight-chunk scratch bounds");
            ff.x = scratch.normalized;
            ff.act = ff.routed + batch*16384;
            ff.output = ff.x;
            ff.up = ff.x + batch*2048;
        } else if constexpr (Parts == 6) {
            require(sixChunks && fusedPanel, "six chunks require fused activation");
            constexpr int panel = SixGroups::longRows*2048*4;
            constexpr int activation = (SixGroups::longRows+256)*512*4;
            static_assert(batch*(16384+512) <= panel && batch*4096 <= activation);
            // Projection reads [0,102) MiB and writes [102,129.5) MiB.
            // Down then overwrites [0,96) MiB. The shared product uses
            // [96,99) for gate, [102,114) for its transpose and [114,126)
            // for up then shared down. Weighted output can replace the
            // transpose once both shared projections have finished.
            ff.routed = loan.get<float>(panel);
            ff.x = loan.get<float>(activation);
            ff.act = ff.routed + batch*16384;
            ff.output = ff.x;
            ff.up = ff.x + batch*2048;
            sixGroups = loan.get<SixGroups>(1);
            if (quadGate) {
                if (tripleGate) {
                    tripleIndex = loan.get<triple_gate::Schedule>(1);
                    wideIndex = &tripleIndex->down;
                } else
                    wideIndex = loan.get<quad_routes::Schedule>(1);
                sixIndex = &wideIndex->base;
            } else {
                sixIndex = loan.get<SixIndex>(1);
            }
        } else if constexpr (Parts == 4) {
            // Both products consume the same 78 MiB input panel. After up,
            // reuse that storage for the disjoint 64 MiB down result and
            // 19.5 MiB down activation. The list must outlive both.
            constexpr int activation = (FourGroups::longRows + 256)*512*4;
            static_assert(batch*16384 + activation >= 4*activation);
            ff.routed = loan.get<float>(batch*16384);
            // Fusion writes x while still reading the entire 78 MiB panel.
            // Move the future shared up buffer ahead of x, placing x at
            // 80 MiB instead of 64 MiB without increasing the allocation.
            static_assert(batch*(16384+4096) >= 4*activation);
            if (fusedPanel)
                ff.up = loan.get<float>(batch*4096);
            ff.x = loan.get<float>(activation);
            fourGroups = loan.get<FourGroups>(1);
        } else {
            loan.get<float>(WindowGateFloats);
            ff.x = scratch.x;
        }
        ff.input = inputs;
        // On the prefill stream route() consumes all logits before
        // stageExpertInputs writes the same storage as the gate panel.
        ff.router = Parts==10 ? ff.routed : loan.get<float>(batch*256);
        ff.coeff = loan.get<float>(batch*8);
        ff.chosen = loan.get<int>(batch*8);
        if constexpr (Parts < 6) {
            if (!large || !fusedPanel)
                ff.up = loan.get<float>(batch*4096);
            ff.act = loan.get<float>(batch*4096);
            if constexpr (!large)
                ff.routed = loan.get<float>(batch*16384);
            ff.output = loan.get<float>(batch*2048);
        }
        ff.sg = loan.get<float>(batch);
        // swiglu finishes reading up before the shared down projection.
        ff.shared = large ? ff.up : loan.get<float>(batch*2048);
        if constexpr (Parts == 10)
            require(loan.used == 176900608, "unexpected ten-chunk loan");
        if constexpr (Parts == 8)
            require(loan.used == 144877056, "unexpected eight-chunk loan");
        if constexpr (Parts == 6)
            require(loan.size-loan.used == 425472, "unexpected six-chunk loan");
        work = &ff;
        tokens = records;
        moe(n,batch);
        fourGroups = nullptr;
        sixGroups = nullptr;
        sixIndex = nullptr;
        tenGroups = nullptr;
        tenIndex = nullptr;
        eightGroups = nullptr;
        eightIndex = nullptr;
        wideIndex = nullptr;
        tripleIndex = nullptr;
        for (int i = 0; i < Parts; ++i) {
            F val = ff.output + i*b*2048, lo = mixer + i*b*260;
            inject<<<dim3(32,b),256,0,s>>>(res[i],val,lo);
            if (features && !mixedTaps && l >= 19 && l <= 35 && l % 4 == 3)
                traceFeatures<<<dim3(8,b),256,0,s>>>(records+i*b,res[i],val,lo,false,(l-19)/4,features);
        }
        tokens = saved;
        work = &scratch;
    }
    // Advance the mapped layers over a strip of prompt chunks. The temporary
    // residuals use the existing stage allocation, and the first resident bank
    // is borrowed until its own weights are restored for the remaining layers.
    // By default the ordinary forward path runs the final head.
    void reserveSweepHost() {
        if (!sweepHost.data)
            sweepHost.alloc(size_t(sweepCapacity()) * chunk * sizeof(Input), true);
    }
    void stageSweep(const vector<int> &ids, int pos, int count, int b, Input *all, int tailRows = 0) {
        require(!tailRows || hostWorkers, "partial sweep needs parallel input staging");
        if (hostWorkers) {
            // sweep() joins the stream before the next call can reuse this buffer.
            const int rows = count * b + tailRows;
            const size_t bytes = size_t(rows) * sizeof(Input);
            reserveSweepHost();
            require(sweepHost.size >= bytes, "host sweep staging too small");
            auto dst = reinterpret_cast<Input *>(sweepHost.data);
            {
                Range r("parallel ngram gather");
#ifdef QRAFT_DYNAMIC35
                if (pleStore && pleStore->direct())
                    gatherRows(ids, pos, rows, dst);
                else
#endif
                    hostWorkers->run(rows, [&](size_t lo, size_t hi) {
                        gatherRows(ids, pos + int(lo), int(hi - lo), dst + lo);
                    });
            }
            Range r("bulk ngram transfer");
            CHECK(cudaMemcpyAsync(all, dst, bytes, cudaMemcpyHostToDevice, s));
        } else {
            for (int j = 0; j < count; j++) {
                gather(ids, pos + j * b, b);
                CHECK(cudaMemcpyAsync(all + j * b, pinned, b * sizeof(Input), cudaMemcpyHostToDevice, s));
                sync();
            }
        }
    }
    int sweep(const vector<int> &ids, int pos, int remaining, int throughHead = 0) {
        constexpr int width = 8192;
        int limit = (remaining - 1) / chunk;
        int parked = parkedPlanes();
        SweepPlan borrowed = futureKV ? futurePlan(pos, limit, &parked) : SweepPlan{};
        int count = futureKV ? borrowed.count : std::min(limit, sweepCapacity());
        if (!sweepMode || count < 2)
            return 0;
        SweepTail tail;
        if (throughHead && count == limit) {
            require(futureKV && hostOverlap && useEight() && !useTen() && model.hostPacked && !decoding &&
                        !journal && !verifyOutput && !mappedInput && traceDir.empty() &&
                        throughHead <= cap - pos && size_t(pos + throughHead) <= ids.size(),
                    "unsupported tail sweep");
            auto plan = sweepTailPlan(throughHead, chunk, count);
            // Reserve whole planes even for short batches. Do not change the
            // original full chunks or shrink the prompt if the loan won't fit.
            int slots = count + plan.slots();
            auto extended = futurePlan(pos, slots);
            if (plan.rows() && extended.count == slots && slots <= sweepCapacity()) {
                tail = plan;
                borrowed = extended;
                fprintf(stderr, "sweep_tail pos=%d rows=%d first=%d second=%d\n",
                        pos + count * chunk, tail.rows(), tail.first, tail.second);
            }
        }
        int b = chunk, first = model.hostLayers, stop = first + int(pipeline);
        // A stripe alternates between the first two resident banks. Choose parity
        // so the last two copies restore both original resident banks in place.
        auto destination = [&](int l) { return first + (pipeline ? ((l ^ first) & 1) : 0); };
        auto copyLayer = [&](int l, cudaStream_t stream) {
            auto bank = model.banks[l], target = model.banks[destination(l)];
            require(bank.bytes() <= target.bytes(), "stage size");
            sweepPayload += size_t(bank.bytes()) * 256;
            ++sweepCopies;
            CHECK(cudaMemcpyAsync(target.base, bank.backing, size_t(bank.bytes()) * 256, cudaMemcpyHostToDevice,
                                  stream));
        };
        // During prefill the reserved decode slots immediately below staging
        // have no owner. Resident banks end before those bytes. The stream
        // joins before phase relocation takes the entire pool back.
        if (wideSweep)
            require(!decoding && model.elastic && model.overlayBytes >= 210 * MiB &&
                        prefill.staging == model.poolBase + model.poolSize,
                    "wide sweep placement");
        F rows = (F)(prefill.staging - (wideSweep ? model.extraSlotsBytes : 0));
        F extra = nullptr;
        if (windowBytes()) {
            require(routeWindow && futureKV && wideSweep && b == 256 && !decoding, "expert window workspace");
            extra = rows;
            rows += windowBytes()/sizeof(float);
        }
        int local = int(sweepSpace() / (b * width * sizeof(float)));
        const size_t elements = size_t(b) * width;
        int staged = borrowed.count ? int(sweepInputs->size / (elements * sizeof(float))) : 0;
        auto residual = [&](int j) -> F {
            if (futureKV) {
                if (j < borrowed.borrowed()) {
                    int row = borrowed.startRow(j, pos, b);
                    return reinterpret_cast<F>(cache[borrowed.layer(j)].kv + size_t(row) * 1024);
                }
                j -= borrowed.borrowed();
                if (j < staged)
                    return reinterpret_cast<F>(sweepInputs->data) + j * elements;
                j -= staged;
            }
            if (j < local)
                return rows + j * elements;
            return reinterpret_cast<F>(sweepExtra) + (j - local + (futureKV ? parked : 0)) * elements;
        };
        if (futureKV && useTen()) {
            require(size_t(count)*b*sizeof(Input) <= size_t(parked)*(elements*sizeof(float)) &&
                        borrowed.permanent == local + staged + int(sweepExtraBytes/(elements*sizeof(float))) - parked,
                    "ten-chunk parked input overlap");
        }
        Input *all = futureKV ? reinterpret_cast<Input *>(sweepExtra)
                              : sweepInputs ? reinterpret_cast<Input *>(sweepInputs->data)
                                            : reinterpret_cast<Input *>(rows + count * elements);
        if (futureKV)
            fprintf(stderr, "future_sweep pos=%d chunks=%d borrowed=%d first_cache=%d permanent=%d\n",
                    pos, count, borrowed.borrowed(), borrowed.firstCache, borrowed.permanent);
        Range range("prefill layer sweep");
        if (hostOverlap) {
            // The first bank and the gathered inputs are disjoint. Submit the
            // transfer before gathering. The compute stream consumes both in order.
            require(hostWorkers && pipeline && futureKV && wideSweep, "unsupported host overlap");
            reserveSweepHost();
            copyLayer(0, s);
        }
        stageSweep(ids, pos, count, b, all, tail.rows());
        for (int l = 0; l <= stop; l++) {
            if (pipeline && l)
                CHECK(cudaStreamWaitEvent(s, joinEvent));
            else if (!hostOverlap)
                copyLayer(l, s);
            sweptBase = model.banks[destination(l)].base;
            if (pipeline && l < stop) {
                // The preceding layer no longer needs the other bank.
                CHECK(cudaEventRecord(forkEvent, s));
                CHECK(cudaStreamWaitEvent(side, forkEvent));
                copyLayer(l + 1, side);
                CHECK(cudaEventRecord(joinEvent, side));
            }
            sweptLayer = l;
            for (int j = 0; j < count + tail.slots(); j++) {
                tailStep = j >= count;
                const int n = !tailStep ? b : j == count ? tail.first : tail.second;
                const int offset = !tailStep ? j*b : count*b + (j == count ? 0 : tail.first);
                // Keep token and PLE expansion and any leftovers on the
                // single path. Keep a six-chunk remainder before falling
                // back to individual chunks when eight no longer fit.
                const int window = useTen() ? nextExpertWindow(count-j) :
                                   useEight() && j+8<=count ? 8 : sixChunks ? 6 : fourChunks ? 4 : 2;
                int parts = routeWindow && l >= 2 && j + window <= count ? window : 1;
                if (parts == 10)
                    tenWindows += l == stop ? 40 - l : 1;
                if (parts == 8)
                    eightWindows += l == stop ? 40 - l : 1;
                if (parts == 6)
                    sixWindows += l == stop ? 40 - l : 1;
                if (parts == 4)
                    fourWindows += l == stop ? 40 - l : 1;
                if (parts > 1)
                    require(b == 256 && width == 8192 && groupedMode && prefill.splitTiles && pairRoutes &&
                                model.hostPacked && residualQ8 && zipDown && work == &scratch,
                            "unsupported expert window");
                Input *dst = parts == 10 ? tenRecords(extra) :
                             parts >= 4 ? reinterpret_cast<Input *>(scratch.up) :
                             parts == 2 ? reinterpret_cast<Input *>(scratch.shared) : tokens;
                size_t bytes = size_t(n) * width * sizeof(float);
                CHECK(cudaMemcpyAsync(dst, all + offset, parts*n*sizeof(Input), cudaMemcpyDeviceToDevice, s));
                if (l > 0)
                    CHECK(cudaMemcpyAsync(work->res, residual(j), bytes, cudaMemcpyDeviceToDevice, s));
                F second = scratch.routed + b*8192;
                auto plane = [&](int i) { return i == 1 ? second : extra + (i-2)*elements; };
                for (int i = 1; i < parts; ++i)
                    CHECK(cudaMemcpyAsync(plane(i), residual(j+i), bytes, cudaMemcpyDeviceToDevice, s));
                auto step = [&]() {
                    if (parts > 1) {
                        for (int i = l; i < (l == stop ? 40 : l+1); ++i) {
                            if (parts == 10)
                                windowLayer<10>(i, extra);
                            else if (parts == 8)
                                windowLayer<8>(i, extra);
                            else if (parts == 6)
                                windowLayer<6>(i, extra);
                            else if (parts == 4)
                                windowLayer<4>(i, extra);
                            else
                                windowLayer<2>(i, nullptr);
                        }
                        return;
                    }
                    if (l == 0)
                        expand<<<dim3(8, n), 256, 0, s>>>(tokens, work->res, work->ngram, nullptr);
                    if (l == 1)
                        expand<<<dim3(8, n), 256, 0, s>>>(tokens, work->normalized, work->ngram, nullptr);
                    if (l < stop)
                        layer(l, n);
                    else
                        for (int i = l; i < 40; i++)
                            layer(i, n);
                };
#if defined(QRAFT_CAPTURE_Q8) || defined(QRAFT_CAPTURE_SELECTION)
                // Observe one real window without capturing host I/O in a CUDA graph.
                if (probe.request(pos,l,j,stop,parts)) {
                    probe.token = pos + offset;
                    observeWindow = true;
                    step();
                    observeWindow = false;
                } else
#endif
                // One-shot tail widths must never reuse a full-width graph.
                if (graph && !tailStep) {
                    auto &exec = graphs[(parts == 10 ? 15000 : parts == 8 ? 14000 : parts == 6 ? 13000 : parts == 4 ? 12000 : parts == 2 ? 11000 : 10000) + l];
                    if (!exec) {
                        cudaGraph_t g;
                        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                        step();
                        CHECK(cudaStreamEndCapture(s, &g));
                        CHECK(cudaGraphInstantiate(&exec, g, 0));
                        CHECK(cudaGraphDestroy(g));
                    }
                    CHECK(cudaGraphLaunch(exec, s));
                } else
                    step();
                if (l < stop) {
                    CHECK(cudaMemcpyAsync(residual(j), work->res, bytes, cudaMemcpyDeviceToDevice, s));
                    for (int i = 1; i < parts; ++i)
                        CHECK(cudaMemcpyAsync(residual(j+i), plane(i), bytes, cudaMemcpyDeviceToDevice, s));
                }
                j += parts-1;
            }
        }
        sweptLayer = -1;
        tailStep = false;
        if (tail.rows()) {
            require(!alternateMixer, "unbalanced tail mixer");
            finalHead(tail.last());
            CHECK(cudaGetLastError());
        }
        sync();
        return count * b + tail.rows();
    }
    void forward(int b, bool head) {
        require(!strip.data || !decoding || b == 1 || (verifyOutput && b <= decodeRows),
                "phase workspace exceeded");
        if (journal && b > 1) {
            require(decoding && verifyOutput && head && b <= 8, "journal requires block verification");
            journalCopy(false);
        }
        auto &a = *work;
        bool mapped = mappedInput || (decoding && directIO && head && b == 1);
        expand<<<dim3(8, b), 256, 0, s>>>(mapped ? pinned : tokens, a.res, a.ngram, mapped ? tokens : nullptr);
        trace("ple", a.ngram, b * 2048);
        trace("embedding", a.res, 8192 * b);
        for (int l = 0; l < 40; l++) {
            layer(l, b);
            if (!traceDir.empty()) {
                string key = std::to_string(l);
                trace("x" + key, a.res, 8192 * b);
                trace("r" + key, a.chosen, 8 * b);
                if (l % 4 != 3)
                    trace("s" + key, state->state[l - l / 4], 32 * 128 * 128);
            }
        }
        require(!alternateMixer, "unbalanced mixer scratch");
        if (head && verifyOutput) {
            hc("output_hc_", b, true);
            if (outputType == Q8) {
#ifdef QRAFT_DYNAMIC35
                if (panelHeadQ8 && prefill.verifyScratch && prefill.packed) {
                    B w = get("output.weight").gpu;
                    switch (b) {
                    case 2: return projectQ8<2>(w, a.input);
                    case 3: return projectQ8<3>(w, a.input);
                    case 4: return projectQ8<4>(w, a.input);
                    case 6: return projectQ8<6>(w, a.input);
                    case 8: return projectQ8<8>(w, a.input);
                    }
                }
#endif
                linear(s, get("output.weight"), a.input, verifyOutput, b);
                return;
            }
            if (signedOutput) {
                auto w=get("output.weight").gpu;
                if(b==1) {
                    signedHead<8,1,0,4><<<62080,128,0,s>>>(w,a.input,verifyOutput);
                    return;
                }
                auto buf=prefill.verifyScratch;
                require(buf && blockWidth(b),"signed head width");
                packInputs<<<dim3(4,b),128,0,s>>>(a.input,buf,2048,2048);
                if (tileOutput) {
                    switch (b) {
                        case 2: return launchTileHead<2>(s,w,(C)buf,verifyOutput);
                        case 3: return launchTileHead<3>(s,w,(C)buf,verifyOutput);
                        case 4: return launchTileHead<4>(s,w,(C)buf,verifyOutput);
                        case 6: return launchTileHead<6>(s,w,(C)buf,verifyOutput);
                        case 8: return launchTileHead<8>(s,w,(C)buf,verifyOutput);
                    }
                }
                if(b==2) signedHead<1,2,3,6><<<62080,128,0,s>>>(w,(C)buf,verifyOutput);
                if(b==3) signedHead<4,3,2,8><<<62080,128,0,s>>>(w,(C)buf,verifyOutput);
                if(b==4) wideSix<1,4,2,1,4><<<62080,128,0,s>>>(w,(C)buf,verifyOutput);
                if(b==6) signedHead<1,6,0,1><<<62080,128,0,s>>>(w,(C)buf,verifyOutput);
                if(b==8) signedHead<1,8,0,1><<<62080,128,0,s>>>(w,(C)buf,verifyOutput);
            } else if (!headLayout)
                linear(s, get("output.weight"), a.input, verifyOutput, b);
            else if (vectorHead && blockWidth(b)) {
                auto buf = prefill.verifyScratch;
                require(buf != nullptr, "missing verify scratch");
                packInputs<<<dim3(4, b), 128, 0, s>>>(a.input, buf, 2048, 2048);
                auto w = get("output.weight").gpu;
                if (b == 3)
                    packedHead<2, 3, true><<<62080, 128, 0, s>>>(w, (C)buf, verifyOutput);
                if (b == 6)
                    packedHead<1, 6, true><<<62080, 128, 0, s>>>(w, (C)buf, verifyOutput);
                if (b == 8)
                    packedHead<1, 8, true><<<62080, 128, 0, s>>>(w, (C)buf, verifyOutput);
                if (b == 4)
                    packedHead<2, 4, true><<<62080, 128, 0, s>>>(w, (C)buf, verifyOutput);
                if (b == 2)
                    packedHead<4, 2, true><<<62080, 128, 0, s>>>(w, (C)buf, verifyOutput);
            } else if (b == 8)
                packedHead<1, 8><<<62080, 128, 0, s>>>(get("output.weight").gpu, a.input, verifyOutput);
            else if (b == 4)
                packedHead<2, 4><<<62080, 128, 0, s>>>(get("output.weight").gpu, a.input, verifyOutput);
            else if (b == 2)
                packedHead<4, 2><<<62080, 128, 0, s>>>(get("output.weight").gpu, a.input, verifyOutput);
            else
                for (int j = 0; j < b; j++)
                    packedHead<8><<<62080, 128, 0, s>>>(get("output.weight").gpu, a.input + j * 2048,
                                                        verifyOutput + j * 248320);
            return;
        }
        if (head)
            finalHead(b);
    }
    void finalHead(int b) {
        auto &a = *work;
        if (b > 1)
            CHECK(cudaMemcpyAsync(a.res, a.res + (b - 1) * 8192, 8192 * sizeof(float),
                                  cudaMemcpyDeviceToDevice, s));
        hc("output_hc_", 1, true);
        if (outputType == Q8)
            linear(s, get("output.weight"), a.input, logits, 1);
        else if (signedOutput)
            signedHead<8,1,0,4><<<62080,128,0,s>>>(get("output.weight").gpu,a.input,logits);
        else if (headLayout)
            packedHead<8><<<62080, 128, 0, s>>>(get("output.weight").gpu, a.input, logits);
        else
            linear(s, get("output.weight"), a.input, logits, 1);
        trace("logits", logits, 248320);
    }
    cudaGraphExec_t captured(int b, bool head, bool io) {
        bool batchIO = decoding && head && verifyList;
        auto &exec =
            graphs[(directJournal ? 131072 : 0) + (mixBatch ? 65536 : 0) + (pleBatch ? 32768 : 0) + (rotateState && journal ? 16384 : 0) +
                   (head ? b : -b) +
                   (variant ? 2048 : 0) + (decoding ? 4096 : 0) + (batchIO ? 8192 : 0)];
        if (!exec) {
            cudaGraph_t g;
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            if (io && measureStart)
                CHECK(cudaEventRecordWithFlags(measureStart, s, cudaEventRecordExternal));
            if (batchIO || (io && !directIO))
                CHECK(cudaMemcpyAsync(tokens, pinned, b * sizeof(Input), cudaMemcpyHostToDevice, s));
            forward(b, head);
            if (batchIO) {
                static_assert(sizeof(Groups) >= 8 * 485 * 4 * sizeof(MaxPair));
                auto list = reinterpret_cast<MaxPair *>(groups);
                candidates<512, true><<<dim3(485, b), 512, 0, s>>>(verifyOutput, list);
                CHECK(cudaMemcpyAsync(verifyList, list, b * 485 * 4 * sizeof(MaxPair), cudaMemcpyDeviceToHost,
                                      s));
            }
            if (io) {
                auto shortlist = directIO ? capturedList : (MaxPair *)groups;
                if (narrowList)
                    candidates<512><<<485, 512, 0, s>>>(logits, shortlist);
                else
                    candidates<128><<<1940, 128, 0, s>>>(logits, shortlist);
                if (!directIO)
                    CHECK(cudaMemcpyAsync(capturedList, shortlist,
                                          (narrowList ? 485 : 1940) * 4 * sizeof(MaxPair),
                                          cudaMemcpyDeviceToHost, s));
                if (measureEnd)
                    CHECK(cudaEventRecordWithFlags(measureEnd, s, cudaEventRecordExternal));
            }
            CHECK(cudaStreamEndCapture(s, &g));
            CHECK(cudaGraphInstantiate(&exec, g, 0));
            CHECK(cudaGraphDestroy(g));
        }
        return exec;
    }
    // In a live conversation these positions came from the user or tools.
    // Every row is committed. Keep the same width and causal update order,
    // but omit the speculative journal, output projection and sampling.
    void consumeKnown(const vector<int> &ids, int pos, int count) {
        require(decoding && graph && !mappedInput && !journalWidth && verifyOutput && decodeRows == 8 &&
                    pos >= 0 && count > 0 && count % 8 == 0 && pos + count <= cap &&
                    pos + count <= int(ids.size()) && chunk >= 8,
                "known input range");
        Range range("known input");
        publishState();
        auto saved = journal;
        journal = nullptr;
        auto exec = captured(8, false, false);
        journal = saved;
        // Each in-flight copy has its own pinned rows. Device tokens are
        // consumed in order on s. Join before reusing any of the host rows.
        while (count) {
            int n = std::min(count, chunk / 8 * 8);
            gatherRows(ids, pos, n, pinned);
            for (int offset = 0; offset < n; offset += 8) {
                CHECK(cudaMemcpyAsync(tokens, pinned + offset, 8 * sizeof(Input), cudaMemcpyHostToDevice, s));
                CHECK(cudaGraphLaunch(exec, s));
            }
            sync();
            pos += n;
            count -= n;
        }
    }
    void run(const vector<int> &ids, int pos, int b, bool head, bool wait = true) {
        require(pos >= 0 && b > 0 && b <= chunk && pos + b <= cap, "capacity");
        if (journal) {
            require(!journalWidth, "uncommitted verification");
            if (b > 1)
                journalWidth = b;
        }
        if (rotateState && journal) {
            require(decoding && head && b <= 8 && traceDir.empty(), "rotating state requires verifier");
            CHECK(cudaMemsetAsync(&journal->active, alternateState ? 1 : 0, 1, s));
        }
        gather(ids, pos, b);
        bool io = decoding && capturedList && head && b == 1;
        bool batchIO = decoding && head && verifyList;
        if (batchIO)
            require(b <= 8 && wait && graph, "graph shortlist requires synchronous verifier");
        if (!mappedInput && !io && !batchIO) {
            Range range("ngram transfer");
            CHECK(cudaMemcpyAsync(tokens, pinned, b * sizeof(Input), cudaMemcpyHostToDevice, s));
        }
        if (!graph)
            forward(b, head);
        else {
            auto exec = captured(b, head, io);
            CHECK(submission::launch(exec, s, submission::Target));
        }
        CHECK(cudaGetLastError());
        if (wait)
            sync();
        if (io && wait && measureStart) {
            float elapsed = 0;
            CHECK(cudaEventElapsedTime(&elapsed, measureStart, measureEnd));
            graphSamples.push_back(elapsed);
        }
    }
};
