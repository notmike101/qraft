#pragma once
#include "linear.cuh"
#include "warp_finish.cuh"

// Across a batch the same 256 routed rows and one shared gate score use
// the same weights. Traverse each row in dot<F32> order. Share weight loads
// within a warp, or put neighboring query tiles near each other in the grid.
template <int T, int Unroll, bool Interleave, int Finish = 0>
__global__ void routePanel(B gate, B shared, const float *__restrict__ x, F out, F scalar, int batch) {
    const int tiles = (batch + T - 1) / T;
    int block = blockIdx.y * gridDim.x + blockIdx.x;
    int first = (Interleave ? block % tiles : int(blockIdx.y)) * T;
    int row = (Interleave ? block / tiles : int(blockIdx.x)) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= 257)
        return;
    int lane = threadIdx.x & 31;
    auto w = reinterpret_cast<C>(row == 256 ? shared : gate + row * 8192);
    C input[T];
    float z[T] = {};
#pragma unroll
    for (int i = 0; i < T; i++)
        input[i] = x + min(first + i, batch - 1) * 2048;
#pragma unroll Unroll
    for (int j = 0; j < 2048; j += 32) {
        float weight = w[j + lane];
#pragma unroll
        for (int i = 0; i < T; i++)
            z[i] += input[i][j + lane] * weight;
    }
    F dest = row == 256 ? scalar : out + row;
    int pitch = row == 256 ? 1 : 256;
    if constexpr (Finish) {
        float sum = finishTile<T>(z, lane);
        int t = first + lane / (32 / T);
        if (lane % (32 / T) == 0 && t < batch)
            dest[t * pitch] = sum;
    } else {
#pragma unroll
        for (int i = 0; i < T; i++) {
            float sum = warpSum(z[i]);
            if (!lane && first + i < batch)
                dest[(first + i) * pitch] = sum;
        }
    }
}

template <int Threads, int T, int U, bool Interleave, int Finish = 0>
inline void routeGrid(cudaStream_t s, B gate, B shared, C x, F out, F scalar, int b) {
    constexpr int groups = 256 / (Threads / 32) + 1;
    routePanel<T, U, Interleave, Finish>
        <<<dim3(groups, (b + T - 1) / T), Threads, 0, s>>>(gate, shared, x, out, scalar, b);
}

inline void launchRoutePanel(cudaStream_t s, B gate, B shared, C x, F out, F scalar, int b) {
    if (b == 1)
        routeGrid<64, 1, 64, false>(s, gate, shared, x, out, scalar, b);
    else if (b == 2)
        routeGrid<64, 1, 64, true>(s, gate, shared, x, out, scalar, b);
    else if (b <= 4)
        routeGrid<32, 1, 64, true>(s, gate, shared, x, out, scalar, b);
    else
        routeGrid<64, 2, 64, true>(s, gate, shared, x, out, scalar, b);
}
