#pragma once
#include "signed_prompt.cuh"
#include "folded_prompt.cuh"

namespace signed_fold {
// Same loop as byte_q8::product<N,5>. Only the last reduction changes.
template<int N, int Bits>
__global__ void __launch_bounds__(128,3)
signedFold(B w, const float4 *__restrict__ x, F y, int m) {
    int lane = threadIdx.x%32, first = blockIdx.y*16;
    int row = (blockIdx.z*gridDim.x+blockIdx.x)*16 + threadIdx.x/32*4;
    auto codes = reinterpret_cast<const unsigned *>(w) + row*(N/4) + lane;
    auto scales = reinterpret_cast<const uint2 *>(w + N*m) + row*(N/128);
    float acc[16][4] = {};
#pragma unroll 4
    for (int k = 0; k < N/128; ++k) {
        float4 q[4];
        uint2 d[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            q[r] = byte_q8::expand<5>(codes[r*(N/4)+k*32]);
            d[r] = scales[r*(N/128)+k];
        }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            float4 v[4];
#pragma unroll
            for (int p = 0; p < 4; ++p)
                v[p] = x[(first/4+p)*N+k*128+32*f+lane];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                unsigned bits = (f < 2 ? d[r].x : d[r].y) >> (16*(f%2));
                float scale = __half2float(__ushort_as_half(bits & 65535));
                float code = f==0 ? q[r].x : f==1 ? q[r].y : f==2 ? q[r].z : q[r].w;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    acc[4*p][r] += v[p].x * scale * code;
                    acc[4*p+1][r] += v[p].y * scale * code;
                    acc[4*p+2][r] += v[p].z * scale * code;
                    acc[4*p+3][r] += v[p].w * scale * code;
                }
            }
        }
    }
    if constexpr (Bits==4) {
        float result[2];
#pragma unroll
        for (int r=0; r<2; ++r) {
            float vals[32];
#pragma unroll
            for (int i=0; i<32; ++i)
                vals[i] = acc[i/2][(i%2)*2+r];
            result[r] = prompt_fold::finish<4>(vals,lane);
        }
        F out = y+(first+lane/2)*m+row;
        reinterpret_cast<float2 *>(out)[lane&1] = make_float2(result[0],result[1]);
    } else {
#pragma unroll
        for (int offset = 0; offset < 64; offset += 32) {
            float vals[32];
#pragma unroll
            for (int j = 0; j < 32; ++j)
                vals[j] = acc[(offset+j)/4][j%4];
            y[(first+(offset+lane)/4)*m+row+lane%4] = prompt_fold::finish<Bits>(vals,lane);
        }
    }
}

// At four folded stages each lane owns two adjacent output columns.
// Packing overwrites the same workspace used by the ordinary Q8 path.
template<int N>
void project(cudaStream_t stream, B w, C input, F y, F temp, int m, int batch) {
    static_assert(N==2048 || N==4096);
    auto panel = reinterpret_cast<float4 *>(temp);
    prompt_fold::pack<N,N,4><<<dim3(N/256,batch/4),256,0,stream>>>(input,panel);
    signedFold<N,4><<<dim3(4,batch/16,m/64),128,0,stream>>>(w,panel,y,m);
}
}
