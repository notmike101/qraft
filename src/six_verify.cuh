#pragma once
#include "dense_six.cuh"
#include "panel.cuh"

namespace dense_six {
// Consume the existing FP32 HC panel. Each lane accumulates its original
// 64 columns in order. Only the final shuffle may use padded columns.
template<int T, int R, int U>
__global__ void __launch_bounds__(128,3) verify(B w, const float4 *__restrict__ x, F y) {
    constexpr int P=T<=2?2:T<=4?4:8;
    static_assert(R*P<=32 && HeadRows%R==0);
    int row=(blockIdx.x*4+threadIdx.x/32)*R;
    int lane=threadIdx.x%32;
    B tile=w+size_t(row/HeadRows)*HeadBytes;
    float sum[R][T]={};
#pragma unroll U
    for (int k=0;k<8;++k) {
        unsigned q[R],hi[R];
        uint2 sc[R];
        float d[R];
#pragma unroll
        for (int r=0;r<R;++r) {
            int b=(row%HeadRows+r)*8+k;
            q[r]=reinterpret_cast<const unsigned *>(tile)[b*32+lane];
            hi[r]=reinterpret_cast<const unsigned short *>(tile+128*HeadBlocks)[b*32+lane];
            sc[r]=reinterpret_cast<const uint2 *>(tile+192*HeadBlocks)[b*2+lane/16];
            d[r]=__half2float(reinterpret_cast<const half *>(tile+208*HeadBlocks)[b]);
        }
#pragma unroll
        for (int g=0;g<2;++g) {
            float weight[R][4];
#pragma unroll
            for (int r=0;r<R;++r)
#pragma unroll
                for (int j=0;j<4;++j)
                    weight[r][j]=d[r]*sixValue<0>(q[r],hi[r],sc[r],4*g+j);
#pragma unroll
            for (int t=0;t<T;++t) {
                float4 v=x[t*(N/4)+(2*k+g)*32+lane];
#pragma unroll
                for (int r=0;r<R;++r) {
                    sum[r][t]+=weight[r][0]*v.x;
                    sum[r][t]+=weight[r][1]*v.y;
                    sum[r][t]+=weight[r][2]*v.z;
                    sum[r][t]+=weight[r][3]*v.w;
                }
            }
        }
    }
    finishPanel<R,T,0,P>(sum,y,M,row,lane);
}

template<int T,int R,int U=1>
inline void panel(cudaStream_t s, B w, const float4 *x, F y) {
    verify<T,R,U><<<M/(4*R),128,0,s>>>(w,x,y);
}
}
