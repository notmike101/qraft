#pragma once
#include <cuda_pipeline.h>
// Each CTA owns four complete output rows. Keep all source pointers
// immutable across CTAs. The first four CTAs each publish one residual branch.
template <int U, bool Async>
__global__ void mixerDown(B down, C res, C val, C prev, C scale, F next, F normalized, F low) {
    extern __shared__ uint4 area[];
    F y = (float *)area;
    int i = threadIdx.x, lane = i & 31, warp = i / 32;
    int row = blockIdx.x * 4;
    const uint4 *coeff = (const uint4 *)(down + row * 8192);
    const uint4 *scales = (const uint4 *)(down + 260 * 8192 + row * 512);
    if constexpr (Async) {
#pragma unroll
        for (int t = 0; t < 8; t++)
            __pipeline_memcpy_async(area + 2048 + t * 256 + i, coeff + t * 256 + i, 16);
        if (i < 128)
            __pipeline_memcpy_async(area + 4096 + i, scales + i, 16);
        __pipeline_commit();
    }
    __shared__ float part[4][8];
    float v[4][8], gate[4], weights[4][8], base[8];
#pragma unroll
    for (int k = 0; k < 8; k++)
        base[k] = val[i + k * 256];
#pragma unroll
    for (int c = 0; c < 4; c++) {
        gate[c] = 2.f * sig(.25f * prev[256 + c]);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = c * 2048 + k * 256 + i;
            weights[c][k] = scale[j];
            v[c][k] = res[j] + base[k] * gate[c];
        }
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 8; k++)
            sum += v[c][k] * v[c][k];
        sum = warpSum(sum);
        if (!lane)
            part[c][warp] = sum;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 4; c++) {
        float inv = rsqrtf(warpSum(lane < 8 ? part[c][lane] : 0.f) / 2048 + 1e-6f);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = c * 2048 + k * 256 + i;
            float z = v[c][k] * inv * weights[c][k];
            y[j] = z;
            if (blockIdx.x == c) {
                next[j] = v[c][k];
                normalized[j] = z;
            }
        }
    }
    if constexpr (Async)
        __pipeline_wait_prior(0);
    __syncthreads();
    if (warp >= 4)
        return;
    const char4 *q = (const char4 *)(Async ? area + 2048 : coeff) + warp * 2048;
    const uint2 *d = (const uint2 *)(Async ? area + 4096 : scales) + warp * 64;
    float sum = 0;
#pragma unroll U
    for (int k = 0; k < 64; k++) {
        char4 z = q[k * 32 + lane];
        uint2 u = d[k];
        C a = y + k * 128 + lane;
        sum += a[0] * __half2float(__ushort_as_half(u.x & 65535)) * z.x;
        sum += a[32] * __half2float(__ushort_as_half(u.x >> 16)) * z.y;
        sum += a[64] * __half2float(__ushort_as_half(u.y & 65535)) * z.z;
        sum += a[96] * __half2float(__ushort_as_half(u.y >> 16)) * z.w;
    }
    sum = warpSum(sum);
    if (!lane)
        low[row + warp] = row + warp < 256 ? silu(sum * .25f) : sum;
}

// Split the branch normalization over teams of eight warps. The four-way
// implementation uses a warp for each original set of 32 lane sums.
template <int Teams, int Rows, int U, bool Vec = false, int Width = 1, bool Lanes = false>
__global__ __launch_bounds__(Teams * 256 / Width) void teamDown(B down, C res, C val, C prev, C scale, F next,
                                                                F normalized, F low) {
    extern __shared__ uint4 area[];
    constexpr int Size = Teams * 256 / Width;
    constexpr int Q = Rows * 8192 / 16;
    F y = (F)area;
    int i = threadIdx.x, team = i * Width / 256, lane = i & 31, warp = i / 32, t = (i * Width) & 255;
    int row = blockIdx.x * Rows;
    const uint4 *coeff = (const uint4 *)(down + row * 8192);
    const uint4 *scales = (const uint4 *)(down + 260 * 8192 + row * 512);
#pragma unroll
    for (int j = 0; j < Q; j += Size)
        if (i + j < Q && (Rows == 4 || (i + j) / 512 + row < 260))
            __pipeline_memcpy_async(area + 2048 + i + j, coeff + i + j, 16);
    if (i < Rows * 32 && (Rows == 4 || row + i / 32 < 260))
        __pipeline_memcpy_async(area + 2048 + Q + i, scales + i, 16);
    __pipeline_commit();
    __shared__ float part[4][8];
    if constexpr (Width == 1) {
        constexpr int Per = 4 / Teams;
        float v[Per][8], weights[Per][8];
#pragma unroll
        for (int c = 0; c < Per; c++) {
            int branch = team * Per + c;
            float gate = 2.f * sig(.25f * prev[256 + branch]);
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                int j = branch * 2048 + k * 256 + t;
                weights[c][k] = scale[j];
                v[c][k] = res[j] + val[t + k * 256] * gate;
                sum += v[c][k] * v[c][k];
            }
            sum = warpSum(sum);
            if (!lane)
                part[branch][warp % 8] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < Per; c++) {
            int branch = team * Per + c;
            float inv = rsqrtf(warpSum(lane < 8 ? part[branch][lane] : 0.f) / 2048 + 1e-6f);
#pragma unroll
            for (int k = 0; k < 8; k++) {
                int j = branch * 2048 + k * 256 + t;
                float z = v[c][k] * inv * weights[c][k];
                if constexpr (Vec)
                    y[(j / 128) * 128 + lane * 4 + ((j / 32) & 3)] = z;
                else
                    y[j] = z;
                if (blockIdx.x == branch) {
                    next[j] = v[c][k];
                    normalized[j] = z;
                }
            }
        }
    } else {
        static_assert(Teams == 4 && Rows == 4 && !Vec && (Width == 2 || Width == 4));
        struct alignas(Width * 4) Pack {
            float item[Width];
        };
        Pack v[8], weights[8];
        float gate = 2.f * sig(.25f * prev[256 + team]);
        float sum[Width] = {};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = team * 2048 + t + k * 256;
            weights[k] = *(const Pack *)(scale + j);
            Pack x = *(const Pack *)(res + j), value = *(const Pack *)(val + t + k * 256);
#pragma unroll
            for (int r = 0; r < Width; r++) {
                v[k].item[r] = x.item[r] + value.item[r] * gate;
                sum[r] += v[k].item[r] * v[k].item[r];
            }
        }
        // Keep the original XOR butterfly. Its low bits now select registers.
#pragma unroll
        for (int d = 16 / Width; d; d /= 2) {
#pragma unroll
            for (int r = 0; r < Width; r++)
                sum[r] += __shfl_xor_sync(0xffffffff, sum[r], d, 32 / Width);
        }
#pragma unroll
        for (int d = Width / 2; d; d /= 2) {
#pragma unroll
            for (int r = 0; r < d; r++)
                sum[r] += sum[r + d];
        }
        if (!(t & 31))
            part[team][t / 32] = sum[0];
        __syncthreads();
        float inv = rsqrtf(warpSum(lane < 8 ? part[team][lane] : 0.f) / 2048 + 1e-6f);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = team * 2048 + t + k * 256;
            Pack z;
#pragma unroll
            for (int r = 0; r < Width; r++)
                z.item[r] = v[k].item[r] * inv * weights[k].item[r];
            *(Pack *)(y + j) = z;
            if (blockIdx.x == team) {
                *(Pack *)(next + j) = v[k];
                *(Pack *)(normalized + j) = z;
            }
        }
    }
    __pipeline_wait_prior(0);
    __syncthreads();
    if (warp >= Rows || row + warp >= 260)
        return;
    const char4 *q = (const char4 *)(area + 2048) + warp * 2048;
    const uint2 *d = (const uint2 *)(area + 2048 + Q) + warp * 64;
    float sum = 0;
#pragma unroll U
    for (int k = 0; k < 64; k++) {
        char4 z = q[Lanes ? (k / 4) * 128 + lane * 4 + k % 4 : k * 32 + lane];
        uint2 u = d[k];
        C a = y + k * 128 + lane;
        float4 v = Vec ? ((float4 *)y)[k * 32 + lane] : make_float4(a[0], a[32], a[64], a[96]);
        sum += v.x * __half2float(__ushort_as_half(u.x & 65535)) * z.x;
        sum += v.y * __half2float(__ushort_as_half(u.x >> 16)) * z.y;
        sum += v.z * __half2float(__ushort_as_half(u.y & 65535)) * z.z;
        sum += v.w * __half2float(__ushort_as_half(u.y >> 16)) * z.w;
    }
    sum = warpSum(sum);
    if (!lane)
        low[row + warp] = row + warp < 256 ? silu(sum * .25f) : sum;
}
// Split a single projection row among eight warps. All prepare their
// products in parallel, then pass the running FP32 sum to the next warp.
// Exact evaluation order is required even across a segment boundary.
template <bool Async, bool Expand>
__global__ __launch_bounds__(1024) void segmentDown(B down, C res, C val, C prev, C scale, F next, F normalized,
                                                    F low) {
    extern __shared__ uint4 area[];
    F y = (F)area;
    __shared__ float part[4][8], carry[4][32];
    int i = threadIdx.x, l = i % 32, warp = i / 32, branch = i / 256, t = i % 256;
    int r = warp % 4, stage = warp / 4, row = blockIdx.x * 4 + r;
    const uint4 *q = (const uint4 *)(down + blockIdx.x * 32768);
    const uint4 *sc = (const uint4 *)(down + 260 * 8192 + blockIdx.x * 2048);
    if constexpr (Async) {
        __pipeline_memcpy_async(area + 2048 + i, q + i, 16);
        __pipeline_memcpy_async(area + 3072 + i, q + 1024 + i, 16);
        if (i < 128)
            __pipeline_memcpy_async(area + 4096 + i, sc + i, 16);
        __pipeline_commit();
    }
    float a[8], w[8], sum = 0, gate = 2.f * sig(.25f * prev[256 + branch]);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int j = branch * 2048 + k * 256 + t;
        w[k] = scale[j];
        a[k] = res[j] + val[t + k * 256] * gate;
        sum += a[k] * a[k];
    }
    sum = warpSum(sum);
    if (!l)
        part[branch][warp % 8] = sum;
    __syncthreads();
    float inv = rsqrtf(warpSum(l < 8 ? part[branch][l] : 0.f) / 2048 + 1e-6f);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int j = branch * 2048 + k * 256 + t;
        float z = a[k] * inv * w[k];
        y[j] = z;
        if (blockIdx.x == branch) {
            next[j] = a[k];
            normalized[j] = z;
        }
    }
    if constexpr (Async)
        __pipeline_wait_prior(0);
    __syncthreads();
    float scaled[32];
    char4 packed[8];
    float values[32];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int j = stage * 8 + k;
        uint2 d = ((const uint2 *)(Async ? area + 4096 : sc))[r * 64 + j];
        char4 quant = ((const char4 *)(Async ? area + 2048 : q))[(r * 64 + j) * 32 + l];
        packed[k] = quant;
        values[4 * k] = quant.x;
        values[4 * k + 1] = quant.y;
        values[4 * k + 2] = quant.z;
        values[4 * k + 3] = quant.w;
#pragma unroll
        for (int f = 0; f < 4; f++) {
            unsigned b = (f < 2 ? d.x : d.y) >> (16 * (f % 2));
            scaled[4 * k + f] = __fmul_rn(y[j * 128 + 32 * f + l], __half2float(__ushort_as_half(b & 65535)));
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int s = 0; s < 8; s++) {
        if (s == stage) {
            float z = s ? carry[r][l] : 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                char4 v = packed[k];
                z = __fmaf_rn(scaled[4 * k], Expand ? values[4 * k] : float(v.x), z);
                z = __fmaf_rn(scaled[4 * k + 1], Expand ? values[4 * k + 1] : float(v.y), z);
                z = __fmaf_rn(scaled[4 * k + 2], Expand ? values[4 * k + 2] : float(v.z), z);
                z = __fmaf_rn(scaled[4 * k + 3], Expand ? values[4 * k + 3] : float(v.w), z);
            }
            carry[r][l] = z;
        }
        __syncthreads();
    }
    if (stage == 7) {
        float z = warpSum(carry[r][l]);
        if (!l)
            low[row] = row < 256 ? silu(z * .25f) : z;
    }
}
