#pragma once
#include "static_q8.cuh"

// Group the same feature across adjacent positions. Keep each lane on
// k % 32 for every reduction, including the 240-position tail.
template<int V> using PromptGroup = std::conditional_t<V == 4, float4, std::conditional_t<V == 2, float2, float>>;

template<int V, int N>
__global__ void zipPositions(C src, PromptGroup<V> *dst) {
    int col = 256 * blockIdx.x + threadIdx.x;
    C x = src + blockIdx.y * (N * V) + col;
    if constexpr (V == 4)
        dst[blockIdx.y * N + col] = make_float4(x[0], x[N], x[2*N], x[3*N]);
    else
        dst[blockIdx.y * N + col] = make_float2(x[0], x[N]);
}

template<int N, int V, int R, int T, int U, int Blocks, bool Broadcast>
__global__ void __launch_bounds__(128, Blocks)
zippedPrompt(B w, const PromptGroup<V> *__restrict__ x, F y, int m) {
    static_assert(N % 256 == 0 && T % V == 0 && R*T % 32 == 0 && 32 % R == 0);
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.z * gridDim.x + blockIdx.x) * 4 * R + threadIdx.x / 32 * R;
    const int first = blockIdx.y * T;
    auto codes = reinterpret_cast<const unsigned *>(w) + row * (N/4) + lane;
    auto scales = reinterpret_cast<const uint2 *>(w + N*m) + row * (N/128);
    float acc[T][R] = {};
    [[maybe_unused]] unsigned words[R];
#pragma unroll U
    for (int k = 0; k < N/128; ++k) {
        unsigned q[R];
        uint2 d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q[r] = codes[r * (N/4) + k*32];
            if constexpr (Broadcast) {
                if (k % 16 == 0)
                    words[r] = reinterpret_cast<const unsigned *>(scales + r*(N/128) + k)[lane];
                d[r].x = __shfl_sync(0xffffffff, words[r], 2*(k%16));
                d[r].y = __shfl_sync(0xffffffff, words[r], 2*(k%16)+1);
            } else
                d[r] = scales[r * (N/128) + k];
        }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            float v[T];
#pragma unroll
            for (int p = 0; p < T/V; ++p) {
                auto a = x[(first/V + p)*N + k*128 + 32*f + lane];
                if constexpr (V == 1)
                    v[p] = a;
                else {
                    v[p*V] = a.x;
                    v[p*V+1] = a.y;
                    if constexpr (V == 4) {
                        v[p*V+2] = a.z;
                        v[p*V+3] = a.w;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                unsigned bits = (f < 2 ? d[r].x : d[r].y) >> (16*(f%2));
                float scale = __half2float(__ushort_as_half(bits & 65535));
                float code = float((signed char)(q[r] >> (8*f)));
#pragma unroll
                for (int p = 0; p < T; ++p)
                    acc[p][r] += v[p] * scale * code;
            }
        }
    }
#pragma unroll
    for (int offset = 0; offset < R*T; offset += 32) {
        float vals[32];
#pragma unroll
        for (int j = 0; j < 32; ++j)
            vals[j] = acc[(offset+j)/R][j%R];
        y[(first + (offset+lane)/R)*m + row + lane%R] = reduceScatter<16>(vals, lane);
    }
}

template<int N, int V, int R, int T, int U, int Blocks, int Stripe, bool Broadcast = false>
inline void zipProjection(cudaStream_t stream, B w, C input, F y, F temp, int m, int batch) {
    static_assert(V == 1 || V == 2 || V == 4);
    static_assert(!Broadcast || N % 2048 == 0);
    auto panel = reinterpret_cast<PromptGroup<V> *>(temp);
    if constexpr (V != 1)
        zipPositions<V,N><<<dim3(N/256, batch/V), 256, 0, stream>>>(input, panel);
    const auto *data = V == 1 ? reinterpret_cast<const PromptGroup<V> *>(input) : panel;
    dim3 grid(Stripe, batch/T, m/(4*R*Stripe));
    zippedPrompt<N,V,R,T,U,Blocks,Broadcast><<<grid, 128, 0, stream>>>(w, data, y, m);
}
