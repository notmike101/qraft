#pragma once
#include "scatter.cuh"

// Process one complete 64-position sparse split. Each selected 4-row KV
// block belongs to eight adjacent heads. Keep the key contraction order,
// the FP32 softmax reductions and the value order of the 4-head path.
namespace qsa_heads {
template <int U, bool Vector, bool Together>
__device__ __forceinline__ void fullBlock(C query, const half *cache, const int *indices, F out, int chunks) {
    int t = blockIdx.z, split = blockIdx.x, group = blockIdx.y;
    int i = threadIdx.x, lane = i % 32, warp = i / 32;
    const half *kv = cache + 256 * group;
    const int *ids = indices + 512 * t + 16 * split;
    C q = query + 8192 * t + 4096 * group;
    __shared__ float scores[8][68];
    [[maybe_unused]] __shared__ float4 prob[Vector ? 128 : 1];
    constexpr int count = Together ? 2 : 1;
#pragma unroll
    for (int step = 0; step < 2; step += count) {
        float dot[count][32] = {};
        const half *keys[count];
#pragma unroll
        for (int g = 0; g < count; ++g)
            keys[g] = kv + 4096 * ids[2 * warp + step + g];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float x[8];
#pragma unroll
            for (int h = 0; h < 8; ++h)
                x[h] = q[512 * h + 32 * r + lane];
#pragma unroll
            for (int g = 0; g < count; ++g)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float k = __half2float(keys[g][1024 * j + 32 * r + lane]);
#pragma unroll
                    for (int h = 0; h < 8; ++h)
                        dot[g][4 * h + j] += x[h] * k;
                }
        }
#pragma unroll
        for (int g = 0; g < count; ++g)
            scores[lane / 4][8 * warp + 4 * (step + g) + lane % 4] = reduceScatter<16>(dot[g], lane) * .0625f;
    }
    __syncthreads();
    float a = scores[warp][lane], b = scores[warp][lane + 32];
    float peak = fmaxf(a, b);
#pragma unroll
    for (int k = 16; k; k /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, k));
    float p0 = expf(a - peak), p1 = expf(b - peak);
    if constexpr (Vector) {
        reinterpret_cast<F>(prob)[(warp / 4 * 64 + lane) * 4 + warp % 4] = p0;
        reinterpret_cast<F>(prob)[(warp / 4 * 64 + lane + 32) * 4 + warp % 4] = p1;
    } else {
        scores[warp][lane] = p0;
        scores[warp][lane + 32] = p1;
    }
    float sum = warpSum(p0) + warpSum(p1);
    F dst = out + ((16 * t + 8 * group) * chunks + split) * 258;
    if (!lane) {
        dst[warp * chunks * 258 + 256] = peak;
        dst[warp * chunks * 258 + 257] = sum;
    }
    __syncthreads();
    float v[8] = {};
#pragma unroll U
    for (int g = 0; g < 16; ++g) {
        const half *base = kv + 4096 * ids[g] + 512 + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __half2float(base[1024 * j]);
            if constexpr (Vector) {
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    float4 p = prob[64 * z + 4 * g + j];
                    v[4 * z] += p.x * x;
                    v[4 * z + 1] += p.y * x;
                    v[4 * z + 2] += p.z * x;
                    v[4 * z + 3] += p.w * x;
                }
            } else {
#pragma unroll
                for (int z = 0; z < 8; ++z)
                    v[z] += scores[z][4 * g + j] * x;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h)
        dst[258 * chunks * h + i] = v[h];
}
} // namespace qsa_heads
