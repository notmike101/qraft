#pragma once
#include "dense_six.cuh"

namespace dense_six {
// Keep the compact weight planes resident and double the row reuse of
// each activation load. Each warp writes two complete 32-way scatters.
template<int T,int R,int U>
__global__ void __launch_bounds__(128,3) stripe(B w,const float4 *__restrict__ x,F y) {
    static_assert(T*R==64 && T%4==0 && HeadRows%R==0);
    int row=((blockIdx.z*gridDim.x+blockIdx.x)*4+threadIdx.x/32)*R,l=threadIdx.x%32;
    int pos=blockIdx.y*T;
    B tile=w+size_t(row/HeadRows)*HeadBytes;
    float sum[2][32]={};
#pragma unroll U
    for (int k=0;k<8;++k) {
        unsigned q[R],hi[R];
        uint2 sc[R];
        float d[R];
#pragma unroll
        for (int r=0;r<R;++r) {
            int b=(row%HeadRows+r)*8+k;
            q[r]=reinterpret_cast<const unsigned *>(tile)[b*32+l];
            hi[r]=reinterpret_cast<const unsigned short *>(tile+128*HeadBlocks)[b*32+l];
            sc[r]=reinterpret_cast<const uint2 *>(tile+192*HeadBlocks)[b*2+l/16];
            d[r]=__half2float(reinterpret_cast<const half *>(tile+208*HeadBlocks)[b]);
        }
#pragma unroll
        for (int j=0;j<8;++j) {
            float v[T];
#pragma unroll
            for (int t=0;t<T;t+=4) {
                auto z=x[(pos+t)/4*N+k*256+j*32+l];
                v[t]=z.x;v[t+1]=z.y;v[t+2]=z.z;v[t+3]=z.w;
            }
#pragma unroll
            for (int r=0;r<R;++r) {
                float a=d[r]*sixValue<0>(q[r],hi[r],sc[r],j);
#pragma unroll
                for (int t=0;t<T;++t)
                    sum[(t*R+r)/32][(t*R+r)%32]+=a*v[t];
            }
        }
    }
#pragma unroll
    for (int i=0;i<2;++i)
        y[(pos+(l+i*32)/R)*M+row+l%R]=reduceScatter<16>(sum[i],l);
}

inline void prompt256(cudaStream_t stream,B weights,C input,F out,F temp) {
    auto x=reinterpret_cast<float4 *>(temp);
    zipPositions<4,N><<<dim3(N/256,64),256,0,stream>>>(input,x);
    stripe<16,4,2><<<dim3(4,16,M/64),128,0,stream>>>(weights,x,out);
}
}
