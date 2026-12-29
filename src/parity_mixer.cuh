#pragma once
#include "prompt_math.cuh"

namespace packed_norm {
// Specialize zipProducts for the two four-row tiles. Keep the same lane,
// scale and FP32 accumulation order, including the four injection rows.
template<int N, int T>
__device__ __forceinline__ void signedProduct(B w, const float4 *__restrict__ x, int m,
                                               int lane, int row, int first, float (&acc)[T][4]) {
    auto codes = reinterpret_cast<const unsigned *>(w) + row*(N/4) + lane;
    auto scales = reinterpret_cast<const uint2 *>(w + N*m) + row*(N/128);
#pragma unroll 2
    for (int k=0; k<N/128; ++k) {
        unsigned q[4];
        uint2 d[4];
#pragma unroll
        for (int r=0; r<4; ++r) {
            q[r] = codes[r*(N/4)+k*32];
            d[r] = scales[r*(N/128)+k];
        }
#pragma unroll
        for (int f=0; f<4; ++f) {
            float4 v[T/4];
#pragma unroll
            for (int p=0; p<T/4; ++p)
                v[p] = x[(first/4+p)*N+k*128+32*f+lane];
#pragma unroll
            for (int r=0; r<4; ++r) {
                unsigned bits = (f<2 ? d[r].x : d[r].y) >> (16*(f%2));
                float scale = __half2float(__ushort_as_half(bits & 65535));
                float code = f==1 ? byte_q8::signExtend<1>(q[r]) : float((signed char)(q[r] >> (8*f)));
#pragma unroll
                for (int p=0; p<T/4; ++p) {
                    acc[4*p][r] += v[p].x * scale * code;
                    acc[4*p+1][r] += v[p].y * scale * code;
                    acc[4*p+2][r] += v[p].z * scale * code;
                    acc[4*p+3][r] += v[p].w * scale * code;
                }
            }
        }
    }
}

// The last warp of rows holds injection values and bypasses activation.
// A warp produces four columns across eight tokens. Flip the destination
// token, never the reduction tree or the ordinary 260-column record.
__global__ void __launch_bounds__(128,5)
parityDown(B w, const float4 *__restrict__ packed, F low, F panel) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.z*16+(threadIdx.x/32)*4;
    if (row >= 260) return;
    int first = blockIdx.y*8;
    float acc[8][4] = {};
    signedProduct<8192>(w,packed,260,lane,row,first,acc);
    float v[32];
#pragma unroll
    for (int i=0; i<32; ++i) v[i] = acc[i/4][i%4];
    float y = reduceScatter<16>(v,lane);
    int col = row+lane%4, token = first+lane/4;
    if (row < 256) {
        y = silu(y*.25f);
        int p = token ^ ((col & 30) >> 1);
        panel[(p/4*256+col)*4+p%4] = y;
    }
    low[token*260+col] = y;
}

// Four warps own the same four features in the four residual branches.
// Retire the gate in shared memory and read the normalized panel directly.
template<bool Planar>
__global__ void __launch_bounds__(128,4)
parityUp(B w, const float4 *__restrict__ panel, C packed, F output) {
    __shared__ __align__(8) float gain[4][64];
    int lane = threadIdx.x & 31, branch = threadIdx.x/32;
    int col = blockIdx.x*4;
    int first = blockIdx.y*16;
    float acc[16][4] = {};
    signedProduct<256>(w,panel,features,lane,branch*width+col,first,acc);
    float pair[2];
#pragma unroll
    for (int r=0; r<2; ++r) {
        float v[32];
#pragma unroll
        for (int i=0; i<32; ++i) v[i] = acc[i/2][(i%2)*2+r];
        pair[r] = sig(prompt_fold::finish<4>(v,lane));
    }
    if constexpr (Planar) {
        gain[branch][lane] = pair[0];
        gain[branch][lane+32] = pair[1];
    } else {
        reinterpret_cast<float2 *>(gain[branch])[lane] = make_float2(pair[0],pair[1]);
    }
    __syncthreads();
    int i = threadIdx.x;
    if (i < 64) {
        int p = first+i/4, k = col+i%4;
        float x = 0;
#pragma unroll
        for (int c=0; c<4; ++c)
            x += packed[(p/4*features+c*width+k)*4+p%4]*gain[c][Planar ? (i%2)*32+i/2 : i];
        output[p*width+k] = x*.25f;
    }
}
}
