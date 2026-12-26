#pragma once
#include "qsa.cuh"

// The index and the generated suffix are always on device. Only the immutable
// prompt K/V pages compete with experts. All sizes are in four-token blocks.
namespace kvfifo {
constexpr int prefix = 37500, reserve = 128, capacity = 12000, first = 2, count = 10 - first;
constexpr int gap = prefix - capacity, probes = 128;
constexpr size_t page = 8192, full = (prefix + reserve) * page, keptBytes = (capacity + reserve) * page;
constexpr size_t pool = full * count, reclaimed = (full - keptBytes) * count;
// Redistribute the same 96,000 page slots. Indices refer to attention
// layers, not backbone blocks. The generated suffix never enters the FIFO.
constexpr int maxPages = 20000;
constexpr int pages(int i, bool split) {
    return !split ? capacity : i == 2 ? maxPages : i <= 6 ? 10000 : i <= 8 ? 11000 : 14000;
}
constexpr size_t removedAfter(int i, bool split) {
    size_t bytes = 0;
    for (int j = i + 1; j < first + count; ++j)
        bytes += (prefix - pages(j, split)) * page;
    return bytes;
}
static_assert(removedAfter(first - 1, true) == reclaimed);
static_assert(removedAfter(first - 1, false) == reclaimed);
// The immutable FIFO window always covers the first 150000 positions.
// Any later prompt rows and all generated rows have permanent device slots.
constexpr size_t rowBytes = page / 4;
constexpr int firstSuffix = prefix * 4;
constexpr int defaultTokens = (prefix + reserve) * 4;
struct Layout {
    size_t layer;
    bool split;
    explicit Layout(int tokens, bool distribute = false) : layer(size_t(tokens) * rowBytes), split(distribute) {
        require(tokens >= defaultTokens && tokens <= 262144 && tokens % 4 == 0, "KV window size");
    }
    size_t before(int i) const { return (i - first) * layer; }
    size_t after(int i) const {
        return before(i) + removedAfter(i - 1, split);
    }
    void preserve(cudaStream_t stream, Byte *base, int i, int occupied) const {
        require(i >= first && i < first + count && occupied >= firstSuffix &&
                    size_t(occupied) * rowBytes <= layer,
                "KV suffix bounds");
        size_t offset = prefix * page;
        size_t delta = after(i) + pages(i, split) * page - before(i) - offset;
        require(delta == removedAfter(i, split), "KV relocation direction");
        if (!delta)
            return;
        // Direct D2D copies cannot overlap. Traverse the original rows from
        // the high end, splitting at the shift distance when near capacity.
        size_t left = size_t(occupied - firstSuffix) * rowBytes;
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
    int slot[prefix], owner[maxPages];
    int2 copy[8 * 512];
};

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
template<int Pages = capacity>
__global__ void resolve(Directory *d, int *ids) {
    constexpr int capacity = Pages, gap = prefix - Pages;
    __shared__ int busy[512], available[512], hitScan[17], missScan[17];
    int i = threadIdx.x, key = ids[i], cursor = d->cursor;
    int slot = key < prefix ? d->slot[key] : key - gap;
    busy[i] = 0;
    __syncthreads();
    if (slot >= 0 && slot < capacity) {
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
    }
    if (n) {
        int r = rank(!busy[i], hitScan);
        if (!busy[i] && r < n)
            available[r] = (cursor + i) % capacity;
        __syncthreads();
        if (slot < 0) {
            slot = available[m];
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
template<int Pages = capacity>
__global__ void resolveBlock(Directory *d, int *ids, int batch) {
    constexpr int capacity = Pages, gap = prefix - Pages;
    __shared__ int busy[4096], available[4096], scan[17];
    int lane = threadIdx.x, cursor = d->cursor;
    for (int i = lane; i < batch * 512; i += 512)
        busy[i] = 0;
    __syncthreads();
    for (int i = lane; i < batch * 512; i += 512) {
        int key = ids[i];
        if (key < prefix) {
            int slot = d->slot[key];
            if (slot >= 0) {
                int delta = (slot + capacity - cursor) % capacity;
                if (delta < batch * 512)
                    atomicExch(busy + delta, 1);
            }
        }
    }
    __syncthreads();
    int count = 0;
    for (int i = lane; i < batch * 512; i += 512) {
        bool take = !busy[i];
        int p = rank(take, scan);
        if (take)
            available[count + p] = (cursor + i) % capacity;
        count += scan[16];
        __syncthreads();
    }
    int used = 0;
    for (int i = lane; i < batch * 512; i += 512) {
        int key = ids[i];
        int slot = key < prefix ? d->slot[key] : key - gap;
        int p = rank(slot < 0, scan);
        if (slot < 0) {
            slot = available[used + p];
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
        d->misses = used;
        d->total += used;
        if (used)
            d->cursor = (available[used - 1] + 1) % capacity;
    }
}
// Keep integer indexing specialized. Runtime division on every page would
// also change the uniform control. The layout is fixed before graph capture.
template<int Pages>
inline void dispatch(cudaStream_t stream, Directory *d, int *ids, int batch, bool multi) {
    static_assert(Pages >= 8 * 512 && Pages <= maxPages);
    if (multi)
        resolveBlock<Pages><<<1, 512, 0, stream>>>(d, ids, batch);
    else
        resolve<Pages><<<1, 512, 0, stream>>>(d, ids);
}
inline void resolvePages(cudaStream_t stream, Directory *d, int *ids, int batch, bool multi, int n) {
    require(batch > 0 && batch <= 8 && (multi || batch == 1), "invalid FIFO verification width");
    switch (n) {
    case capacity: return dispatch<capacity>(stream, d, ids, batch, multi);
    case 10000: return dispatch<10000>(stream, d, ids, batch, multi);
    case 11000: return dispatch<11000>(stream, d, ids, batch, multi);
    case 14000: return dispatch<14000>(stream, d, ids, batch, multi);
    case maxPages: return dispatch<maxPages>(stream, d, ids, batch, multi);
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
__global__ void prepare(Input *rows) {
    rows[threadIdx.x].pos = prefix * 4 - 1;
}
__global__ void average(C scores, F out, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= prefix)
        return;
    float sum = 0;
    for (int t = 0; t < probes; t++)
        sum += scores[t * stride + i];
    out[i] = sum;
}
} // namespace kvfifo
