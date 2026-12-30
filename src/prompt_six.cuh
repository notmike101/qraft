#pragma once
#include "dense_six.cuh"

namespace dense_six {
// Expand adjacent output rows into float4 once per window. Never round the
// decoded coefficient to half or change the lane that consumes a column.
__global__ void expandRows(B w, float4 *expanded) {
    int row=4*blockIdx.x, k=threadIdx.x/32, lane=threadIdx.x%32;
    B tile=w+size_t(row/HeadRows)*HeadBytes;
    float f[4][8];
#pragma unroll
    for (int r=0;r<4;++r) {
        int b=(row%HeadRows+r)*8+k;
        auto q=reinterpret_cast<const unsigned *>(tile)[b*32+lane];
        auto hi=reinterpret_cast<const unsigned short *>(tile+128*HeadBlocks)[b*32+lane];
        auto sc=reinterpret_cast<const uint2 *>(tile+192*HeadBlocks)[b*2+lane/16];
        float d=__half2float(reinterpret_cast<const half *>(tile+208*HeadBlocks)[b]);
#pragma unroll
        for (int j=0;j<8;++j)
            f[r][j]=d*sixValue<0>(q,hi,sc,j);
    }
#pragma unroll
    for (int j=0;j<8;++j)
        expanded[blockIdx.x*N+k*256+j*32+lane]=make_float4(f[0][j],f[1][j],f[2][j],f[3][j]);
}

// Within a column, interleave the four neighboring row products. Each
// partial sum still visits its original lane's 64 coefficients in order.
template<int T,int R,int Y,int U>
__global__ void __launch_bounds__(128,3)
expandedProduct(const float4 *__restrict__ w,const float4 *__restrict__ x,F y) {
    static_assert(R*T==64 && T%4==0 && R%4==0);
    int warp=threadIdx.x/32,l=threadIdx.x%32;
    int row=(blockIdx.y*(4/Y)+warp/Y)*R;
    int pos=(blockIdx.x*Y+warp%Y)*T;
    float sum[2][32]={};
#pragma unroll U
    for (int k=0;k<64;++k) {
        int col=k*32+l;
        float a[R],v[T];
#pragma unroll
        for (int i=0;i<R;i+=4) {
            auto z=w[(row+i)/4*N+col];
            a[i]=z.x;a[i+1]=z.y;a[i+2]=z.z;a[i+3]=z.w;
        }
#pragma unroll
        for (int i=0;i<T;i+=4) {
            auto z=x[(pos+i)/4*N+col];
            v[i]=z.x;v[i+1]=z.y;v[i+2]=z.z;v[i+3]=z.w;
        }
#pragma unroll
        for (int t=0;t<T;++t)
#pragma unroll
            for (int r=0;r<R;++r)
                sum[(t*R+r)/32][(t*R+r)%32]+=a[r]*v[t];
    }
#pragma unroll
    for (int i=0;i<2;++i)
        y[(pos+(l+i*32)/R)*M+row+l%R]=reduceScatter<16>(sum[i],l);
}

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
}
