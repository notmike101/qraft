#pragma once
#include "static_q8.cuh"

template<int V, int N, int Pitch = N>
__global__ void zipPositions(C src, PromptGroup<V> *dst) {
    int col = 256 * blockIdx.x + threadIdx.x;
    static_assert(Pitch >= N);
    C x = src + blockIdx.y * (Pitch * V) + col;
    if constexpr (V == 4)
        dst[blockIdx.y * N + col] = make_float4(x[0], x[Pitch], x[2*Pitch], x[3*Pitch]);
    else
        dst[blockIdx.y * N + col] = make_float2(x[0], x[Pitch]);
}

template<int N, int V, int R, int T, int U, int Blocks, bool Broadcast,
         int Threads = 128, bool Bias = false>
__global__ void __launch_bounds__(Threads, Blocks)
zippedPrompt(B w, const PromptGroup<V> *__restrict__ x, F y, int m) {
    static_assert(N % 256 == 0 && T % V == 0 && R*T % 32 == 0 && 32 % R == 0);
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.z * gridDim.x + blockIdx.x) * (Threads/32) * R + threadIdx.x / 32 * R;
    if constexpr (N == 8192) {
        static_assert(260 % R == 0);
        if (row >= m)
            return;
    }
    const int first = blockIdx.y * T;
    float acc[T][R] = {};
    zipProducts<N,V,R,T,U,Broadcast,Bias>(w,x,m,lane,row,first,acc);
#pragma unroll
    for (int offset = 0; offset < R*T; offset += 32) {
        float vals[32];
#pragma unroll
        for (int j = 0; j < 32; ++j)
            vals[j] = acc[(offset+j)/R][j%R];
        y[(first + (offset+lane)/R)*m + row + lane%R] = reduceScatter<16>(vals, lane);
    }
}

template<int N, int V, int R, int T, int U, int Blocks, int Stripe, bool Broadcast = false,
         int Pitch = N, int Threads = 128, bool Bias = false>
inline void zipProjection(cudaStream_t stream, B w, C input, F y, F temp, int m, int batch) {
    static_assert(V == 1 || V == 2 || V == 4);
    static_assert(!Broadcast || N % 2048 == 0);
    static_assert(Threads==64 || Threads==128 || Threads==256);
    static_assert(Pitch==N || V!=1);
    auto panel = reinterpret_cast<PromptGroup<V> *>(temp);
    if constexpr (V != 1)
        zipPositions<V,N,Pitch><<<dim3(N/256, batch/V), 256, 0, stream>>>(input, panel);
    const auto *data = V == 1 ? reinterpret_cast<const PromptGroup<V> *>(input) : panel;
    constexpr int rows = (Threads/32)*R*Stripe;
    dim3 grid(Stripe, batch/T, N == 8192 ? (m+rows-1)/rows : m/rows);
    zippedPrompt<N,V,R,T,U,Blocks,Broadcast,Threads,Bias><<<grid, Threads, 0, stream>>>(w, data, y, m);
}
