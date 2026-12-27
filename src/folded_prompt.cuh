#pragma once
#include "zipped_prompt.cuh"

namespace prompt_fold {
// Each feature is consumed by lane col % 32. Flip the high position
// bits of a reduction tile using the corresponding high lane bits.
// The XOR never crosses a tile, including at the 240-position tail.
template<int N, int Pitch, int Bits>
__global__ void pack(C x, float4 *out) {
    static_assert(Bits >= 1 && Bits <= 4 && Pitch >= N);
    int col = 256 * blockIdx.x + threadIdx.x;
    constexpr int mask = 32 - (32 >> Bits);
    int flip = (col & mask) >> (Bits == 4 ? 1 : 2);
    C source = x + col;
    int p = blockIdx.y * 4;
    out[blockIdx.y*N+col] = make_float4(
        source[((p+0)^flip)*Pitch], source[((p+1)^flip)*Pitch],
        source[((p+2)^flip)*Pitch], source[((p+3)^flip)*Pitch]);
}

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

template<int N, int T, int U, int Blocks, bool Bias, int Bits>
__global__ void __launch_bounds__(128,Blocks)
projection(B w, const float4 *__restrict__ x, F y, int m) {
    static_assert(T == 8 || T == 16);
    static_assert(Bits < 4 || T == 16);
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.z*gridDim.x+blockIdx.x)*16 + (threadIdx.x/32)*4;
    if constexpr (N == 8192)
        if (row >= m)
            return;
    const int first = blockIdx.y*T;
    float acc[T][4] = {};
    zipProducts<N,4,4,T,U,false,Bias>(w,x,m,lane,row,first,acc);
    if constexpr (Bits == 4) {
        // One partial per row parity. Each lane writes an adjacent pair.
        float result[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i)
                v[i] = acc[i/2][(i%2)*2+r];
            result[r] = finish<Bits>(v,lane);
        }
        F out = y + (first+lane/2)*m + row;
        reinterpret_cast<float2 *>(out)[lane&1] = make_float2(result[0],result[1]);
    } else {
#pragma unroll
        for (int start = 0; start < T; start += 8) {
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i)
                v[i] = acc[start+i/4][i%4];
            y[(first+start+lane/4)*m+row+lane%4] = finish<Bits>(v,lane);
        }
    }
}

template<int N, int Pitch, int T, int U, int Blocks, int Stripe, bool Bias, int Bits>
inline void project(cudaStream_t s, B w, C x, F y, F scratch, int m, int b) {
    auto tmp = reinterpret_cast<float4 *>(scratch);
    pack<N,Pitch,Bits><<<dim3(N/256,b/4),256,0,s>>>(x,tmp);
    constexpr int rows = 16*Stripe;
    dim3 grid(Stripe,b/T,N==8192 ? (m+rows-1)/rows : m/rows);
    projection<N,T,U,Blocks,Bias,Bits><<<grid,128,0,s>>>(w,tmp,y,m);
}
}
