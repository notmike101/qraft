#pragma once
#include "../src/vector_q8.cuh"
#include "../src/static_q8.cuh"
// Diagnostic only. Preserve all per-lane FP32 rounding points.
template<int R,int T,int Stripe,int Blocks,bool Vec,bool Transpose>
__global__ void __launch_bounds__(128,Blocks)
promptLane(B weights,C input,F output,int m) {
    int l=threadIdx.x&31;
    int cta=blockIdx.y*gridDim.x+blockIdx.x;
    int row=(cta/(Stripe*gridDim.y)*Stripe+cta%Stripe)*4*R+threadIdx.x/32*R;
    int start=cta/Stripe%gridDim.y*T;
    const uint4 *codes=(const uint4 *)weights+row*128+l;
    const uint2 *groups=(const uint2 *)(weights+m*2048)+16*row;
    float sums[T][R]={};
#pragma unroll 1
    for(int tile=0;tile<4;tile++) {
        uint4 words[R];
#pragma unroll
        for(int r=0;r<R;r++)
            words[r]=codes[r*128+tile*32];
#pragma unroll
        for(int j=0;j<4;j++) {
            int k=tile*4+j;
            uint2 d[R];
            float4 x[T];
#pragma unroll
            for(int r=0;r<R;r++) d[r]=groups[r*16+k];
#pragma unroll
            for(int i=0;i<T;i++) {
                if constexpr(Vec)
                    x[i]=((const float4 *)input)[(start+i)*512+k*32+l];
                else {
                    C p=input+(start+i)*2048+k*128+l;
                    x[i]=make_float4(p[0],p[32],p[64],p[96]);
                }
            }
#pragma unroll
            for(int z=0;z<4*R;z++) {
                int r=Transpose?(z/4):(z%R),f=Transpose?(z%4):(z/R);
                auto w=words[r];
                unsigned q=j==0?w.x:j==1?w.y:j==2?w.z:w.w;
                float code=float((signed char)(q>>(f*8)));
                float scale=__half2float(__ushort_as_half((f<2?d[r].x:d[r].y)>>(16*(f%2))));
#pragma unroll
                for(int i=0;i<T;i++) {
                    auto v=x[i];
                    float value=f==0?v.x:f==1?v.y:f==2?v.z:v.w;
                    sums[i][r]+=value*scale*code;
                }
            }
        }
    }
#pragma unroll
    for(int base=0;base<R*T;base+=32) {
        float v[32];
#pragma unroll
        for(int i=0;i<32;i++) v[i]=sums[(base+i)/R][i%R];
        output[(start+(base+l)/R)*m+row+l%R]=reduceScatter<16>(v,l);
    }
}
