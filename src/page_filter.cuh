#pragma once
#include "parallel_select.cuh"

// Tile counts are inclusive in descending score order. The last selected
// bucket is always retained in full, even if the row has many equal scores.
struct PageFilter {
    unsigned short cumulative[64][256];
    int offset[64], threshold, count;
    float scores[1024];
    int source[1024];
};

template<int Shift> __device__ __forceinline__ int pageBin(float x) {
    constexpr int midpoint = 128 << (23 - Shift);
    return min(255, max(0, int(__float_as_uint(x) >> Shift) - midpoint + 128));
}

template<int Shift,int Threads>
__global__ void pageHistogram(const Input *in, C scores, int stride, PageFilter *rows) {
    int t = blockIdx.y, tile = blockIdx.x, i = threadIdx.x;
    int n = (in[t].pos + 1) / 4;
    __shared__ int hist[256], totals[8];
    if (i < 256) hist[i] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 1024; j += Threads) {
        int p = tile * 1024 + j + i;
        int bin = p < n ? 255 - pageBin<Shift>(scores[t * stride + p]) : -1;
        unsigned peers = __match_any_sync(0xffffffff, bin);
        if (bin >= 0 && (i & 31) == __ffs(peers) - 1)
            atomicAdd(hist + bin, __popc(peers));
    }
    __syncthreads();
    if (i < 256) {
        int sum = scanWarp(hist[i]);
        if ((i & 31) == 31) totals[i / 32] = sum;
        // All participating threads belong to complete warps.
        hist[i] = sum;
    }
    __syncthreads();
    if (i < 256)
        rows[t].cumulative[tile][i] = hist[i] + __reduce_add_sync(0xffffffff, (i & 31) < i / 32 ? totals[i & 31] : 0);
}

__global__ void pageOffsets(PageFilter *rows, int tiles) {
    auto &r = rows[blockIdx.x];
    int i = threadIdx.x;
    int sum = 0;
#pragma unroll 8
    for (int k = 0; k < tiles; ++k) sum += r.cumulative[k][i];
    __shared__ int first, previous;
    if (!i) first = 255;
    __syncthreads();
    unsigned enough = __ballot_sync(0xffffffff, sum >= 512);
    if (enough && !(i & 31)) atomicMin(&first, i + __ffs(enough) - 1);
    __syncthreads();
    int local = i < tiles ? r.cumulative[i][first] : 0;
    int total = scanWarp(local);
    if (i == 31) previous = total;
    __syncthreads();
    if (i >= 32) total += previous;
    if (i < tiles) r.offset[i] = total - local;
    if (i == tiles - 1) {
        r.count = total;
        r.threshold = 255 - first;
    }
}

// Each warp handles 128 contiguous pages. Assign compact destinations by
// original index. This preserves both ties and the order used by attention.
template<int Shift>
__global__ void pageGather(const Input *in, C scores, int stride, PageFilter *rows) {
    int t = blockIdx.y, tile = blockIdx.x, i = threadIdx.x;
    auto &r = rows[t];
    int n = (in[t].pos + 1) / 4;
    if (n <= 512 || r.count > 1024) return;
    int lane = i & 31, warp = i >> 5, base = tile * 1024 + warp * 128 + lane;
    float values[4];
    unsigned masks[4];
    int count = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int p = base + 32 * j;
        values[j] = p < n ? scores[t * stride + p] : 0;
        masks[j] = __ballot_sync(0xffffffff, p < n && pageBin<Shift>(values[j]) >= r.threshold);
        count += __popc(masks[j]);
    }
    __shared__ int sizes[8];
    if (!lane) sizes[warp] = count;
    __syncthreads();
    int out = r.offset[tile] + __reduce_add_sync(0xffffffff, lane < warp ? sizes[lane] : 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if ((masks[j] >> lane) & 1u) {
            int k = out + __popc(masks[j] & ((1u << lane) - 1u));
            r.scores[k] = values[j];
            r.source[k] = base + 32 * j;
        }
        out += __popc(masks[j]);
    }
}

template<int Shift=19,int Threads=256>
inline void selectPages(cudaStream_t s, const Input *in, C scores, int stride, int *ids,
                        int batch, PageFilter *rows) {
    int tiles = (stride + 1023) / 1024;
    require(batch > 0 && batch <= 8 && tiles >= 1 && tiles <= 64, "page filter shape");
    pageHistogram<Shift,Threads><<<dim3(tiles,batch),Threads,0,s>>>(in,scores,stride,rows);
    pageOffsets<<<batch,256,0,s>>>(rows,tiles);
    pageGather<Shift><<<dim3(tiles,batch),256,0,s>>>(in,scores,stride,rows);
    registerSelect<4,1><<<batch,256,0,s>>>(in,scores,stride,ids,rows);
    parallelSelect<256><<<batch,256,0,s>>>(in,scores,stride,ids,rows);
}
