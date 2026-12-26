#pragma once
#include "packed.cuh"
// Exact Q8 projections for full prompt chunks. Retain activation * scale
// before multiplying by the integer, including the reference reduction tree.
template<int Field, bool Bias>
__device__ __forceinline__ float expandQ8(unsigned packed) {
    // Map [-128,127] to [0,255] as low bits of the FP32 mantissa.
    if constexpr (Bias)
        return __uint_as_float(__byte_perm(packed ^ 0x80808080u,0x4b000000u,0x7650u + Field))-8388736.f;
    return float((signed char)(packed >> (8*Field)));
}

template<int R,int T,int U,int Stripe,int Blocks,bool Bias,int N=2048,int Pitch=N>
__global__ void __launch_bounds__(128,Blocks)
staticPrompt(B weights, C input, F output, int m, int batch) {
    static_assert(N%128==0 && Pitch>=N && Stripe>0);
    static_assert(R*T%32==0 && 32%R==0);
    const int lane=threadIdx.x & 31;
    int block=blockIdx.y*gridDim.x+blockIdx.x;
    int row=((block/(Stripe*gridDim.y))*Stripe + block%Stripe)*4*R+(threadIdx.x/32)*R;
    // The 260-row HC projection ends with one active warp in its final CTA.
    if constexpr (N==8192) {
        static_assert(R==4);
        if (row>=m) return;
    }
    int first=(block/Stripe)%gridDim.y*T;
    const unsigned *codes=reinterpret_cast<const unsigned *>(weights)+row*(N/4)+lane;
    const uint2 *groups=reinterpret_cast<const uint2 *>(weights+m*N)+row*(N/128);
    float sums[T][R]={};
#pragma unroll U
    for(int k=0;k<N/128;k++) {
        // Load the whole row group before summation. All positions in a
        // given activation group see the same weight bytes.
        unsigned q[R];
        uint2 d[R];
#pragma unroll
        for(int i=0;i<R;i++) {
            q[i]=codes[i*(N/4)+k*32];
            d[i]=groups[i*(N/128)+k];
        }
#pragma unroll
        for(int f=0;f<4;f++) {
            float v[T];
#pragma unroll
            for(int j=0;j<T;j++) {
                int pos=first+j;
                if constexpr(T!=8 && T!=16 && T!=4) pos=min(pos,batch-1);
                v[j]=input[pos*Pitch+k*128+f*32+lane];
            }
#pragma unroll
            for(int i=0;i<R;i++) {
                unsigned z=(f<2?d[i].x:d[i].y)>>(16*(f%2));
                float scale=__half2float(__ushort_as_half(z & 65535));
                float code=f==0?expandQ8<0,Bias>(q[i]):f==1?expandQ8<1,Bias>(q[i]):
                           f==2?expandQ8<2,Bias>(q[i]):expandQ8<3,Bias>(q[i]);
#pragma unroll
                for(int j=0;j<T;j++)
                    sums[j][i]+=v[j]*scale*code;
            }
        }
    }
#pragma unroll
    for(int offset=0;offset<R*T;offset+=32) {
        float values[32];
#pragma unroll
        for(int j=0;j<32;j++) values[j]=sums[(offset+j)/R][j%R];
        float sum=reduceScatter<16>(values,lane);
        int pos=first+(offset+lane)/R;
        if(pos<batch) output[pos*m+row+lane%R]=sum;
    }
}

