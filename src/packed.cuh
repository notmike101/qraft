#pragma once
#include "scatter.cuh"
// Q8_0 laid out as a dense plane of signed char4 plus a dense plane of four
// FP16 scales per 128 coefficients. Identical bit patterns and disk footprint.
// Lanes keep their original k % 32 assignments across the transpose.
__global__ void packQ8(B src, Byte *dst, int blocks) {
    int tile = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (tile >= blocks)
        return;
    B p = src + tile * 136;
    char4 q;
    q.x = (signed char)p[2 + lane];
    q.y = (signed char)p[36 + lane];
    q.z = (signed char)p[70 + lane];
    q.w = (signed char)p[104 + lane];
    ((char4 *)dst)[tile * 32 + lane] = q;
    if (lane < 4)
        ((half *)(dst + blocks * 128))[tile * 4 + lane] = *(const half *)(p + lane * 34);
}
// Move the four FP32 components consumed by each lane next to each other.
// This staging kernel leaves the inputs and all dot-product arithmetic intact.
__global__ void packInputs(C src, float4 *dst, int n, int pitch) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n / 4)
        return;
    C x = src + blockIdx.y * pitch + (j / 32) * 128 + j % 32;
    dst[blockIdx.y * (n / 4) + j] = make_float4(x[0], x[32], x[64], x[96]);
}
template <int R, int T, bool Scatter = false, bool Vector = false, int U = 2, int Stripe = 0>
__global__ void packedMatrix(B w, C x, F y, int n, int m, int pitch, int batch) {
    int l = threadIdx.x & 31;
    int col = blockIdx.x, token = blockIdx.y;
    if constexpr (Stripe > 0) {
        int tile = blockIdx.y * gridDim.x + blockIdx.x;
        col = (tile / (Stripe * gridDim.y)) * Stripe + tile % Stripe;
        token = (tile / Stripe) % gridDim.y;
    }
    int row = (col * 4 + threadIdx.x / 32) * R;
    int first = token * T;
    if (row >= m)
        return;
    const uint2 *scales = (const uint2 *)(w + m * n);
    float sums[R][T] = {};
#pragma unroll U
    for (int j = 0; j < n; j += 128) {
        uint2 d[R];
        char4 q[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            int off = (row + r) * n + j;
            d[r] = scales[off / 128];
            q[r] = ((const char4 *)w)[off / 4 + l];
        }
#pragma unroll
        for (int i = 0; i < T; i++) {
            int t = min(first + i, batch - 1);
            float a, b, c, e;
            if constexpr (Vector) {
                float4 v = ((const float4 *)x)[(t * n + j) / 4 + l];
                a = v.x;
                b = v.y;
                c = v.z;
                e = v.w;
            } else {
                C v = x + t * pitch + j + l;
                a = v[0];
                b = v[32];
                c = v[64];
                e = v[96];
            }
#pragma unroll
            for (int r = 0; r < R; r++) {
                float2 u = __half22float2(
                    __halves2half2(__ushort_as_half(d[r].x & 65535), __ushort_as_half(d[r].x >> 16)));
                float2 z = __half22float2(
                    __halves2half2(__ushort_as_half(d[r].y & 65535), __ushort_as_half(d[r].y >> 16)));
                sums[r][i] += a * u.x * q[r].x;
                sums[r][i] += b * u.y * q[r].y;
                sums[r][i] += c * z.x * q[r].z;
                sums[r][i] += e * z.y * q[r].w;
            }
        }
    }
    if constexpr (Scatter) {
        static_assert(R * T % 32 == 0 && 32 % R == 0);
#pragma unroll
        for (int chunk = 0; chunk < R * T; chunk += 32) {
            float values[32];
#pragma unroll
            for (int i = 0; i < 32; i++)
                values[i] = sums[i % R][(i + chunk) / R];
            float z = reduceScatter<16>(values, l);
            int dest = first + (chunk + l) / R;
            if (dest < batch)
                y[dest * m + row + l % R] = z;
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int i = 0; i < T; i++) {
                float z = warpSum(sums[r][i]);
                if (!l && first + i < batch)
                    y[(first + i) * m + row + r] = z;
            }
        }
    }
}
template <int R, int T, bool Scatter = false>
inline void launchPacked(cudaStream_t s, B w, C x, F y, int n, int m, int pitch, int b) {
    dim3 grid((m + 4 * R - 1) / (4 * R), (b + T - 1) / T);
    packedMatrix<R, T, Scatter><<<grid, 128, 0, s>>>(w, x, y, n, m, pitch, b);
}