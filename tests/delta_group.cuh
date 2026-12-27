#pragma once
#include "../src/linear.cuh"

// A lane may own several of the original 32 partial sums. Reduce the
// upper XOR strides locally and keep all four per-lane FMAs in order.
namespace recurrent_test {
template<int Lanes>
__device__ __forceinline__ float sum(float (&v)[32/Lanes]) {
#pragma unroll
    for (int k = 16/Lanes; k; k /= 2)
#pragma unroll
        for (int j = 0; j < k; ++j)
            v[j] += v[j+k];
    float a = v[0];
#pragma unroll
    for (int k = Lanes/2; k; k /= 2)
        a += __shfl_xor_sync(0xffffffff,a,k,Lanes);
    return a;
}

// Distinct rows within one head share the query, key and decay factors.
// The token loop is sequential, including across unrolled iterations.
template<int Lanes, int Rows, int Unroll>
__global__ void deltaGroup(C __restrict__ x, C __restrict__ ab, F __restrict__ state,
                           F __restrict__ output, int batch) {
    static_assert(Lanes == 32 || Lanes == 16 || Lanes == 8);
    static_assert(Rows == 1 || Rows == 2 || Rows == 4);
    constexpr int Parts = 32/Lanes;
    int first = (blockIdx.x*blockDim.x + threadIdx.x)/Lanes * Rows;
    int h = first/128, lane = threadIdx.x%Lanes;
    float v[Rows][4][Parts];
#pragma unroll
    for (int r = 0; r < Rows; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int a = 0; a < Parts; ++a)
                v[r][j][a] = state[(first+r)*128 + 32*j + a*Lanes + lane];

#pragma unroll Unroll
    for (int t = 0; t < batch; ++t) {
        C qk = x + t*12288 + h%16*128 + lane;
        float q[4][Parts], k[4][Parts];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int a = 0; a < Parts; ++a) {
                q[j][a] = qk[32*j + a*Lanes];
                k[j][a] = qk[2048 + 32*j + a*Lanes];
            }
        float beta = ab[t*64 + h], decay = ab[t*64 + h + 32];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float pred[Parts] = {}, y[Parts] = {};
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int a = 0; a < Parts; ++a) {
                    v[r][j][a] *= decay;
                    pred[a] += v[r][j][a]*k[j][a];
                }
            float error = (x[t*12288 + 4096 + first+r] - sum<Lanes>(pred))*beta;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int a = 0; a < Parts; ++a) {
                    v[r][j][a] += error*k[j][a];
                    y[a] += v[r][j][a]*q[j][a];
                }
            float value = sum<Lanes>(y);
            if (!lane)
                output[t*4096 + first+r] = value;
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int a = 0; a < Parts; ++a)
                state[(first+r)*128 + 32*j + a*Lanes + lane] = v[r][j][a];
}
}
