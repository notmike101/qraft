#pragma once
#include "scatter.cuh"

// Full tiles only. Each lane visits exactly the same columns, in order,
// as the single-token F32 or BF16 dot. No FP32 activation is truncated.
template <int Type, int R, int T, int U, int Stripe>
__global__ void floatPanel(B w, C x, F y, int n, int m, int pitch) {
    static_assert((Type == BF || Type == F32) && R * T % 32 == 0 && 32 % R == 0);
    int lane = threadIdx.x & 31;
    int tile = blockIdx.y * gridDim.x + blockIdx.x;
    int col = tile / (Stripe * gridDim.y) * Stripe + tile % Stripe;
    int row = (col * 4 + threadIdx.x / 32) * R;
    int first = ((tile / Stripe) % gridDim.y) * T;
    float sums[T][R] = {};
#pragma unroll U
    for (int j = 0; j < n; j += 32) {
        float weights[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            int off = (row + r) * n + j + lane;
            if constexpr (Type == BF)
                weights[r] = __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(w)[off]);
            else
                weights[r] = reinterpret_cast<C>(w)[off];
        }
#pragma unroll
        for (int i = 0; i < T; i++) {
            float v = x[(first + i) * pitch + j + lane];
#pragma unroll
            for (int r = 0; r < R; r++)
                sums[i][r] += v * weights[r];
        }
    }
#pragma unroll
    for (int p = 0; p < R * T; p += 32) {
        float partial[32];
#pragma unroll
        for (int i = 0; i < 32; i++)
            partial[i] = sums[(p + i) / R][i % R];
        y[(first + (p + lane) / R) * m + row + lane % R] = reduceScatter<16>(partial, lane);
    }
}

template <int Type, int R, int T, int U, int Stripe>
inline void launchFloat(cudaStream_t s, B w, C x, F y, int n, int m, int pitch, int b) {
    require(m % (4 * R * Stripe) == 0 && n % 32 == 0 && b % T == 0, "incomplete dense tile");
    floatPanel<Type, R, T, U, Stripe><<<dim3(m / (4 * R), b / T), 128, 0, s>>>(w, x, y, n, m, pitch);
}