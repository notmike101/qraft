#pragma once
#include "vector_q8.cuh"
// Each lane consumes sixteen Q8 codes in a single load. Scales retain
// their native order and the dot product retains the verifier's order.
template <bool QSA,int T,int R,int Unroll,int Scale>
__global__ void lanePanel(JointInputs p,const float4 *__restrict__ x) {
    constexpr int N=2048, M=QSA?8192:12288, S=QSA?512:64;
    int index=((blockIdx.x*blockDim.x+threadIdx.x)>>5)*R;
    bool main=index>=(QSA?2:1)*S;
    bool value=QSA && index>=S;
    B w=main?p.main:value?p.value:p.side;
    F y=main?p.out:value?p.v:p.aux;
    int m=main?M:S, row=index-(main?(QSA?2:1)*S:value?S:0);
    int lane=threadIdx.x&31;
    const uint4 *q=(const uint4 *)(w+row*N);
    const uint2 *scales=(const uint2 *)(w+m*N)+row*(N/128);
    float a[R][T]={};
#pragma unroll Unroll
    for (int i=0;i<4;i++) {
        uint4 words[R];
#pragma unroll
        for(int r=0;r<R;r++) words[r]=q[r*(N/16)+i*32+lane];
#pragma unroll
        for(int k=0;k<4;k++) {
            int j=4*i+k;
            char4 bytes[R];
            uint2 d[R];
#pragma unroll
            for(int r=0;r<R;r++) {
                auto v=words[r];
                unsigned u=k==0?v.x:k==1?v.y:k==2?v.z:v.w;
                memcpy(&bytes[r],&u,4);
                if constexpr (Scale) {
                    auto pair=((const uint4 *)scales)[r*(N/256)+j/2];
                    d[r]=(k&1)?make_uint2(pair.z,pair.w):make_uint2(pair.x,pair.y);
                } else d[r]=scales[r*(N/128)+j];
            }
#pragma unroll
        for (int t = 0; t < T; t++) {
            float4 v = x[t * (N / 4) + j * 32 + lane];
#pragma unroll
            for (int r = 0; r < R; r++) {
                auto s = d[r];
                auto z = bytes[r];
                a[r][t] += v.x * __half2float(__ushort_as_half(s.x & 65535)) * z.x;
                a[r][t] += v.y * __half2float(__ushort_as_half(s.x >> 16)) * z.y;
                a[r][t] += v.z * __half2float(__ushort_as_half(s.y & 65535)) * z.z;
                a[r][t] += v.w * __half2float(__ushort_as_half(s.y >> 16)) * z.w;
            }
        }
    }
    }
    if constexpr (R * T == 32) {
        float all[32];
#pragma unroll
        for (int i = 0; i < 32; i++)
            all[i] = a[i % R][i / R];
        y[lane / R * m + row + lane % R] = reduceScatter<16>(all, lane);
    } else {
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int t = 0; t < T; t++) {
                float sum = warpSum(a[r][t]);
                if (!lane)
                    y[t * m + row + r] = sum;
            }
    }
}

template <bool QSA,int T,int R,int Unroll,int Scale,int Threads>
inline void runLanePanel(cudaStream_t s,JointInputs p,C x,float4 *buf) {
    constexpr int M=QSA?9216:12352;
    static_assert(M%(Threads/32*R)==0);
    packInputs<<<dim3(4,T),128,0,s>>>(x,buf,2048,2048);
    lanePanel<QSA,T,R,Unroll,Scale><<<M/(Threads/32*R),Threads,0,s>>>(p,buf);
}
