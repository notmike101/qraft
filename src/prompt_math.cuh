#pragma once
#include "device_math.cuh"
#include "scatter.cuh"

// Device arithmetic shared by the ordinary projection kernels and the
// separate prefill module. Do not define entry points in this header.
namespace packed_norm {
constexpr int features = 8192, branches = 4, width = 2048;
}

// Exact Q8 projections for full prompt chunks. Retain activation * scale
// before multiplying by the integer, including the reference reduction tree.
template<int Field, bool Bias>
__device__ __forceinline__ float expandQ8(unsigned packed) {
    // Map [-128,127] to [0,255] as low bits of the FP32 mantissa.
    if constexpr (Bias)
        return __uint_as_float(__byte_perm(packed ^ 0x80808080u,0x4b000000u,0x7650u + Field))-8388736.f;
    return float((signed char)(packed >> (8*Field)));
}

// Group the same feature across adjacent positions. Keep each lane on
// k % 32 for every reduction, including the 240-position tail.
template<int V> using PromptGroup = std::conditional_t<V == 4, float4, std::conditional_t<V == 2, float2, float>>;

// The accumulator order is shared by the reference and permuted reductions.
template<int N, int V, int R, int T, int U, bool Broadcast, bool Bias>
__device__ __forceinline__ void zipProducts(B w, const PromptGroup<V> *__restrict__ x, int m,
                                            int lane, int row, int first, float (&acc)[T][R]) {
    auto codes = reinterpret_cast<const unsigned *>(w) + row * (N/4) + lane;
    auto scales = reinterpret_cast<const uint2 *>(w + N*m) + row * (N/128);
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
                float code;
                if constexpr (Bias)
                    code = f==0 ? expandQ8<0,true>(q[r]) : f==1 ? expandQ8<1,true>(q[r]) :
                           f==2 ? expandQ8<2,true>(q[r]) : expandQ8<3,true>(q[r]);
                else
                    code = float((signed char)(q[r] >> (8*f)));
#pragma unroll
                for (int p = 0; p < T; ++p)
                    acc[p][r] += v[p] * scale * code;
            }
        }
    }
}

namespace prompt_fold {
// Before each permuted step the upper registers of lane (lane ^ D)
// contain the matching lower-register outputs of this lane. Keep the
// original XOR order 16, 8, 4, 2, 1 and resume the usual scatter for
// unpermuted bits. No change to the products or to lane ownership of K.
template<int Bits, int D = 16>
__device__ __forceinline__ float finish(float (&v)[32], int lane) {
    if constexpr (Bits == 0) {
        return reduceScatter<D>(v,lane);
    } else {
#pragma unroll
        for (int i = 0; i < D; ++i)
            v[i] += __shfl_xor_sync(0xffffffff,v[i+D],D);
        return finish<Bits-1,D/2>(v,lane);
    }
}
}

namespace byte_q8 {
template<int Field>
__device__ __forceinline__ float signExtend(unsigned q) {
    // PRMT's high selector bit repeats the sign bit of the source byte.
    constexpr unsigned mask = 0x8880u + 0x1111u*Field;
    int value;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(value) : "r"(q), "n"(mask));
    return float(value);
}
}
