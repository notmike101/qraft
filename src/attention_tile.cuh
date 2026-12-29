#pragma once
#include "scatter.cuh"
#include "eight_heads.cuh"
// For a complete sparse split each warp owns eight keys and four query
// heads. Scatter the 32 independent dots without changing the XOR tree.
// The four rows of one selected KV block are always consecutive.
template <bool Scatter, int U, bool Interleave>
__device__ __forceinline__ void fullSplit(C query, const half *kv, const int *ids, F out, int chunks) {
    int i = threadIdx.x, l = i & 31, w = i / 32;
    __shared__ float scores[4][64], peaks[8], sums[8];
    [[maybe_unused]] __shared__ float4 prob[Interleave ? 64 : 1];
    if constexpr (Scatter) {
        const half *base[2] = {kv + ids[w * 2] * 4096, kv + ids[w * 2 + 1] * 4096};
        float result[32] = {};
#pragma unroll
        for (int r = 0; r < 8; r++) {
            float a[4];
#pragma unroll
            for (int h = 0; h < 4; h++)
                a[h] = query[h * 512 + 32 * r + l];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float k = __half2float(base[j / 4][(j % 4) * 1024 + r * 32 + l]);
#pragma unroll
                for (int h = 0; h < 4; h++)
                    result[h * 8 + j] += a[h] * k;
            }
        }
        scores[l / 8][w * 8 + (l % 8)] = reduceScatter<16>(result, l) * .0625f;
    } else {
#pragma unroll 2
        for (int j = w; j < 64; j += 8) {
            const half *p = kv + ids[j / 4] * 4096 + (j % 4) * 1024;
            float z[4] = {};
#pragma unroll
            for (int r = 0; r < 8; r++) {
                float k = __half2float(p[r * 32 + l]);
#pragma unroll
                for (int h = 0; h < 4; h++)
                    z[h] += query[h * 512 + r * 32 + l] * k;
            }
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float v = warpSum(z[h]);
                if (!l)
                    scores[h][j] = v * .0625f;
            }
        }
    }
    __syncthreads();
    int h = w / 2, j = i % 64;
    float val = scores[h][j], peak = val;
#pragma unroll
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (!l)
        peaks[w] = peak;
    __syncthreads();
    float p = expf(val - fmaxf(peaks[2 * h], peaks[2 * h + 1]));
    if constexpr (Interleave)
        reinterpret_cast<F>(prob)[4 * j + h] = p;
    else
        scores[h][j] = p;
    float sum = warpSum(p);
    if (!l)
        sums[w] = sum;
    __syncthreads();
    float v[4] = {};
#pragma unroll U
    for (int g = 0; g < 16; g++) {
        const half *base = kv + ids[g] * 4096 + 512 + i;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            float x = __half2float(base[r * 1024]);
            if constexpr (Interleave) {
                float4 a = prob[g * 4 + r];
                v[0] += a.x * x;
                v[1] += a.y * x;
                v[2] += a.z * x;
                v[3] += a.w * x;
            } else {
#pragma unroll
                for (int z = 0; z < 4; z++)
                    v[z] += scores[z][g * 4 + r] * x;
            }
        }
    }
#pragma unroll
    for (int z = 0; z < 4; z++) {
        F dst = out + z * chunks * 258;
        dst[i] = v[z];
        if (i == 0) {
            dst[256] = fmaxf(peaks[2 * z], peaks[2 * z + 1]);
            dst[257] = sums[2 * z] + sums[2 * z + 1];
        }
    }
}

// Share the same gathered K/V vector across adjacent query heads. Keep
// each dot, softmax and value accumulation in exactly the original order.
template <int H, bool Gather, int Unroll, int Fast, typename Split>
__device__ __forceinline__ void attentionGroup(const Input *in, C q, Cache c, const int *ids, F partial,
                                                int chunks, int h, int t, Split split) {
    int n = in[t].pos + 1;
    int end = min(512, n / 4) * 4 + n % 4;
    int i = threadIdx.x, l = i % 32, w = i / 32;
    int start = split * 64;
    if (start >= end)
        return;
    C query = q + t * 8192 + h * 512;
    if constexpr (Fast == 4) {
        // The last incomplete split and the dense prefix still use
        // the original per-row source() and softmax computation below.
        static_assert(H == 8);
        if (n > 2051 && start < 2048) {
            qsa_heads::fullBlock<16, false, true>(q, c.kv, ids, partial, chunks);
            return;
        }
    } else if constexpr (Fast) {
        static_assert(H == 4);
        if (n > 2051 && start < 2048) {
            fullSplit<(Fast & 1) != 0, Unroll, (Fast & 2) != 0>(
                query, c.kv + (h / 8) * 256, ids + t * 512 + start / 4,
                partial + ((t * 16 + h) * chunks + split) * 258, chunks);
            return;
        }
    }
    __shared__ float logits[H][64], peaks[H], sums[H][2];
    int limit = min(64, end - start);
    // Each selected block covers four contiguous KV rows. For a complete
    // split, cache the row addresses once before both K and V passes.
    __shared__ int rows[64];
    if constexpr (Gather) {
        if (i < limit)
            rows[i] = source(start + i, n, ids + t * 512);
        __syncthreads();
    }
    for (int j = w; j < limit; j += 8) {
        int row = Gather ? rows[j] : source(start + j, n, ids + t * 512);
        const half *k = c.kv + row * 1024 + (h / 8) * 256;
        float dot[H] = {};
#pragma unroll
        for (int r = 0; r < 8; r++) {
            float a = __half2float(k[r * 32 + l]);
#pragma unroll
            for (int z = 0; z < H; z++)
                dot[z] += query[z * 512 + r * 32 + l] * a;
        }
#pragma unroll
        for (int z = 0; z < H; z++) {
            float v = warpSum(dot[z]);
            if (!l)
                logits[z][j] = v * .0625f;
        }
    }
    __syncthreads();
    if (w < H) {
        float m = l < limit ? logits[w][l] : -INFINITY;
        if (l + 32 < limit)
            m = fmaxf(m, logits[w][l + 32]);
        for (int d = 16; d; d /= 2)
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        if (!l)
            peaks[w] = m;
    }
    __syncthreads();
    // The original reduce(p) reduces two nonzero warps with six zero
    // warps, then adds the first two lane totals as its last operation.
    for (int item = i; item < H * 64; item += 256) {
        int z = item / 64, j = item % 64;
        float p = j < limit ? expf(logits[z][j] - peaks[z]) : 0;
        logits[z][j] = p;
        float s = warpSum(p);
        if (!l) {
            sums[z][j / 32] = s;
        }
    }
    __syncthreads();
    float values[H] = {};
#pragma unroll Unroll
    for (int j = 0; j < limit; j++) {
        int row = Gather ? rows[j] : source(start + j, n, ids + t * 512);
        float v = __half2float(c.kv[row * 1024 + 512 + (h / 8) * 256 + i]);
#pragma unroll
        for (int z = 0; z < H; z++)
            values[z] += logits[z][j] * v;
    }
#pragma unroll
    for (int z = 0; z < H; z++) {
        F out = partial + ((t * 16 + h + z) * chunks + split) * 258;
        out[i] = values[z];
        if (!i) {
            out[256] = peaks[z];
            out[257] = sums[z][0] + sums[z][1];
        }
    }
}

template <int H, bool Gather = false, int Unroll = 8, int Fast = 0>
__global__ void attendTile(const Input *in, C q, Cache c, const int *ids, F partial, int chunks) {
#ifdef QRAFT_SIGNED_SPLIT_PROBE
    // Retain the first probe's different code generation for reproducibility.
    int split = blockIdx.x;
#else
    unsigned split = blockIdx.x;
#endif
    attentionGroup<H,Gather,Unroll,Fast>(in,q,c,ids,partial,chunks,blockIdx.y*H,blockIdx.z,split);
}
