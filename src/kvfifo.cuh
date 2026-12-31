#pragma once
#include "qsa.cuh"

// The index and the generated suffix are always on device. Only the immutable
// prompt K/V pages compete with experts. All sizes are in four-token blocks.
namespace kvfifo {
constexpr int prefix = 37500, reserve = 128, capacity = 12000, first = 2, count = 10 - first;
// The original prior is a set of query vectors, independent of the
// number of prompt rows scored. Only complete immutable pages may move.
#if defined(QRAFT_DYNAMIC5M) || defined(QRAFT_TEST_WINDOW)
constexpr int maxWindow = 48000;
#else
constexpr int maxWindow = prefix;
#endif
constexpr int gap = prefix - capacity, probes = 128;
constexpr size_t page = 8192, full = (prefix + reserve) * page, keptBytes = (capacity + reserve) * page;
constexpr size_t pool = full * count, reclaimed = (full - keptBytes) * count;
// Redistribute the same 96,000 page slots. Indices refer to attention
// layers, not backbone blocks. The generated suffix never enters the FIFO.
constexpr int maxPages = 20000;
constexpr int pages(int i, bool split) {
    return !split ? capacity : i == 2 ? maxPages : i <= 6 ? 10000 : i <= 8 ? 11000 : 14000;
}
constexpr size_t removedAfter(int i, bool split, int window = prefix) {
    size_t bytes = 0;
    for (int j = i + 1; j < first + count; ++j)
        bytes += (window - pages(j, split)) * page;
    return bytes;
}
static_assert(removedAfter(first - 1, true) == reclaimed);
static_assert(removedAfter(first - 1, false) == reclaimed);
// The immutable FIFO window covers at least the first 150000 positions.
// Any later prompt rows and all generated rows have permanent device slots.
constexpr size_t rowBytes = page / 4;
constexpr int firstSuffix = prefix * 4;
constexpr int defaultTokens = (prefix + reserve) * 4;
struct Layout {
    size_t layer;
    bool split;
    int window;
    explicit Layout(int tokens, bool distribute = false, int paged = prefix)
        : layer(size_t(tokens) * rowBytes), split(distribute), window(paged) {
        require(window >= prefix && window <= maxWindow && window * 4 <= tokens, "KV immutable window");
        require(tokens >= defaultTokens && tokens <= 262144 && tokens % 4 == 0, "KV window size");
    }
    size_t before(int i) const { return (i - first) * layer; }
    size_t after(int i) const {
        return before(i) + removedAfter(i - 1, split, window);
    }
    void preserve(cudaStream_t stream, Byte *base, int i, int occupied) const {
        require(i >= first && i < first + count && occupied >= window * 4 &&
                    size_t(occupied) * rowBytes <= layer,
                "KV suffix bounds");
        size_t offset = window * page;
        size_t delta = after(i) + pages(i, split) * page - before(i) - offset;
        require(delta == removedAfter(i, split, window), "KV relocation direction");
        if (!delta)
            return;
        // Direct D2D copies cannot overlap. Traverse the original rows from
        // the high end, splitting at the shift distance when near capacity.
        size_t left = size_t(occupied - window * 4) * rowBytes;
        while (left) {
            size_t bytes = std::min(left, delta);
            left -= bytes;
            auto src = base + before(i) + offset + left;
            CHECK(cudaMemcpyAsync(src + delta, src, bytes, cudaMemcpyDeviceToDevice, stream));
        }
    }
};
struct Directory {
    int cursor, misses, total;
    int slot[maxWindow], owner[maxPages];
    int2 copy[8 * 512];
};

// A first load is not evidence of reuse. Only a hit grants protection.
struct Touches {
    int step;
    int last[maxPages];
};
constexpr int protection = 64;
// Both scans run on one CTA. At most (512 - misses) candidates can be
// protected. The first 512 positions always contain enough victims.
__device__ inline int rank(bool keep, int *offset) {
    unsigned bits = __ballot_sync(0xffffffff, keep);
    int i = threadIdx.x, lane = i % 32;
    if (!lane)
        offset[i / 32] = __popc(bits);
    __syncthreads();
    if (i < 32) {
        int x = i < 16 ? offset[i] : 0;
        for (int d = 1; d < 16; d *= 2) {
            int a = __shfl_up_sync(0xffffffff, x, d);
            if (i >= d)
                x += a;
        }
        __syncwarp();
        if (i < 16)
            offset[i + 1] = x;
        if (!i)
            offset[0] = 0;
    }
    __syncthreads();
    return offset[i / 32] + __popc(bits & ((1u << lane) - 1));
}
template<int Pages = capacity, bool Protect = false>
__global__ void resolve(Directory *d, int *ids, int window, Touches *history) {
    constexpr int capacity = Pages;
    const int gap = window - Pages;
    __shared__ int busy[512], available[512], hitScan[17], missScan[17];
    int i = threadIdx.x, key = ids[i], cursor = d->cursor;
    int slot = key < window ? d->slot[key] : key - gap;
    const int step = Protect ? history->step + 1 : 0;
    busy[i] = 0;
    __syncthreads();
    if (slot >= 0 && slot < capacity) {
        if constexpr (Protect)
            history->last[slot] = step;
        int delta = slot - cursor;
        if (delta < 0)
            delta += capacity;
        if (delta < 512)
            busy[delta] = 1;
    }
    int m = rank(slot < 0, missScan);
    int n = missScan[16];
    if (!i) {
        d->misses = n;
        d->total += n;
        if constexpr (Protect)
            history->step = step;
    }
    if (n) {
        int victim = (cursor + i) % capacity;
        bool take = !busy[i];
        if constexpr (Protect) {
            int stamp = history->last[victim];
            take &= !stamp || step - stamp > protection;
            if (__syncthreads_count(take) < n)
                take = !busy[i];
        }
        int r = rank(take, hitScan);
        if (take && r < n)
            available[r] = victim;
        __syncthreads();
        if (slot < 0) {
            slot = available[m];
            if constexpr (Protect)
                history->last[slot] = 0;
            d->slot[d->owner[slot]] = -1;
            d->owner[slot] = key;
            d->slot[key] = slot;
            d->copy[m] = make_int2(key, slot);
            if (m + 1 == n)
                d->cursor = (slot + 1) % capacity;
        }
    }
    // Use virtual rows in the original coordinate system so the unranked
    // partial block and all suffix writes need no changes to attention.
    ids[i] = slot + gap;
}
// During verification all positions must remain valid together. Mark the
// union of hits before eviction, then resolve misses in token order. Each
// position is sorted and unique. Repeated pages across positions hit the
// slot filled by an earlier position. The suffix is always resident.
template<int Pages = capacity, bool Protect = false>
__global__ void resolveBlock(Directory *d, int *ids, int batch, int window, Touches *history) {
    constexpr int capacity = Pages;
    const int gap = window - Pages;
    __shared__ int busy[4096], available[4096], scan[17];
    int lane = threadIdx.x, cursor = d->cursor;
    const int step = Protect ? history->step + 1 : 0;
    int need = 0;
    for (int i = lane; i < batch * 512; i += 512)
        busy[i] = 0;
    __syncthreads();
    for (int i = lane; i < batch * 512; i += 512) {
        int key = ids[i];
        int slot = key < window ? d->slot[key] : key - gap;
        if (slot >= 0 && slot < capacity) {
            if constexpr (Protect)
                atomicExch(&history->last[slot], step);
            int delta = (slot + capacity - cursor) % capacity;
            if (delta < batch * 512)
                atomicExch(busy + delta, 1);
        }
        // Repeated misses count separately here. The true union is no
        // larger, so rejecting protection on this bound is always safe.
        if constexpr (Protect)
            need += __syncthreads_count(slot < 0);
    }
    __syncthreads();
    int count = 0;
    for (int i = lane; i < batch * 512; i += 512) {
        bool take = !busy[i];
        if constexpr (Protect) {
            int stamp = history->last[(cursor + i) % capacity];
            take &= !stamp || step - stamp > protection;
        }
        int p = rank(take, scan);
        if (take)
            available[count + p] = (cursor + i) % capacity;
        count += scan[16];
        __syncthreads();
    }
    if constexpr (Protect) {
        if (count < need) {
            // FIFO fallback still excludes every hit in the entire batch.
            count = 0;
            for (int i = lane; i < batch * 512; i += 512) {
                int p = rank(!busy[i], scan);
                if (!busy[i])
                    available[count + p] = (cursor + i) % capacity;
                count += scan[16];
                __syncthreads();
            }
        }
    }
    int used = 0;
    for (int i = lane; i < batch * 512; i += 512) {
        int key = ids[i];
        int slot = key < window ? d->slot[key] : key - gap;
        int p = rank(slot < 0, scan);
        if (slot < 0) {
            slot = available[used + p];
            if constexpr (Protect)
                history->last[slot] = 0;
            d->slot[d->owner[slot]] = -1;
            d->owner[slot] = key;
            d->slot[key] = slot;
            d->copy[used + p] = make_int2(key, slot);
        }
        ids[i] = slot + gap;
        used += scan[16];
        __syncthreads();
    }
    if (!lane) {
        if constexpr (Protect)
            history->step = step;
        d->misses = used;
        d->total += used;
        if (used)
            d->cursor = (available[used - 1] + 1) % capacity;
    }
}
// Keep integer indexing specialized. Runtime division on every page would
// also change the uniform control. The layout is fixed before graph capture.
template<int Pages>
inline void dispatch(cudaStream_t stream, Directory *d, int *ids, int batch, bool multi, int window,
                     Touches *history) {
    static_assert(Pages >= 8 * 512 && Pages <= maxPages);
#if defined(QRAFT_DYNAMIC5M) || defined(QRAFT_TEST_WINDOW)
    if (history) {
        if (multi)
            resolveBlock<Pages, true><<<1, 512, 0, stream>>>(d, ids, batch, window, history);
        else
            resolve<Pages, true><<<1, 512, 0, stream>>>(d, ids, window, history);
        return;
    }
#else
    require(!history, "page protection not compiled");
#endif
    if (multi)
        resolveBlock<Pages><<<1, 512, 0, stream>>>(d, ids, batch, window, nullptr);
    else
        resolve<Pages><<<1, 512, 0, stream>>>(d, ids, window, nullptr);
}
inline void resolvePages(cudaStream_t stream, Directory *d, int *ids, int batch, bool multi, int n,
                         int window = prefix, Touches *history = nullptr) {
    require(batch > 0 && batch <= 8 && (multi || batch == 1), "invalid FIFO verification width");
    switch (n) {
    case capacity: return dispatch<capacity>(stream, d, ids, batch, multi, window, history);
    case 10000: return dispatch<10000>(stream, d, ids, batch, multi, window, history);
    case 11000: return dispatch<11000>(stream, d, ids, batch, multi, window, history);
    case 14000: return dispatch<14000>(stream, d, ids, batch, multi, window, history);
    case maxPages: return dispatch<maxPages>(stream, d, ids, batch, multi, window, history);
    default: require(false, "unknown FIFO size");
    }
}
__global__ void fill(const Directory *d, const uint4 *host, uint4 *device) {
    for (int j = blockIdx.x; j < d->misses; j += gridDim.x) {
        int2 m = d->copy[j];
        for (int k = threadIdx.x; k < 512; k += 256)
            device[m.y * 512 + k] = host[m.x * 512 + k];
    }
}
__global__ void gather(const Directory *d, const uint4 *src, uint4 *dst) {
    int from = d->owner[blockIdx.x];
    for (int i = threadIdx.x; i < 512; i += 256)
        dst[blockIdx.x * 512 + i] = src[from * 512 + i];
}
__global__ void prepare(Input *rows, int window) {
    rows[threadIdx.x].pos = window * 4 - 1;
}
__global__ void average(C scores, F out, int stride, int window) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= window)
        return;
    float sum = 0;
    for (int t = 0; t < probes; t++)
        sum += scores[t * stride + i];
    out[i] = sum;
}
} // namespace kvfifo
