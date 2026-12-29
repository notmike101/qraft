#pragma once
#include "zipped_prompt.cuh"

// Exact second-byte conversion for full 16-position tiles. The other
// three bytes retain the native signed conversion used by zippedPrompt.
namespace byte_q8 {
template<int Field>
__device__ __forceinline__ float signExtend(unsigned q) {
    // PRMT's high selector bit repeats the sign bit of the source byte.
    constexpr unsigned mask = 0x8880u + 0x1111u*Field;
    int value;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(value) : "r"(q), "n"(mask));
    return float(value);
}

template<int Mode>
__device__ __forceinline__ float4 expand(unsigned q);

template<>
__device__ __forceinline__ float4 expand<5>(unsigned q) {
    return make_float4(float((signed char)q),signExtend<1>(q),
                       float((signed char)(q >> 16)),float((signed char)(q >> 24)));
}

template<int N, int Mode>
__global__ void __launch_bounds__(128,3)
product(B w, const float4 *__restrict__ x, F y, int m) {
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
            q[r] = expand<Mode>(codes[r*(N/4)+k*32]);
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
#pragma unroll
    for (int offset = 0; offset < 64; offset += 32) {
        float vals[32];
#pragma unroll
        for (int j = 0; j < 32; ++j)
            vals[j] = acc[(offset+j)/4][j%4];
        y[(first+(offset+lane)/4)*m+row+lane%4] = reduceScatter<16>(vals,lane);
    }
}

template<int N>
void project(cudaStream_t stream, B w, C input, F y, F temp, int m, int batch) {
    static_assert(N==2048 || N==4096);
    auto panel = reinterpret_cast<float4 *>(temp);
    zipPositions<4,N><<<dim3(N/256,batch/4),256,0,stream>>>(input,panel);
    product<N,5><<<dim3(4,batch/16,m/64),128,0,stream>>>(w,panel,y,m);
}
}
