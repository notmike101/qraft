#pragma once
#include "delta_group.cuh"

// Only the scratch produced by prepare changes layout. Number components as
// 32 * j + 16 * part + lane so the original FMA and XOR order remains intact.
namespace lane_delta {
template<int W>
__device__ __forceinline__ int pack(int l) {
    return l/(16*W)*(16*W) + (l%16)*W + (l/16)%W;
}

template<int W,bool Shared,bool Major>
__global__ void producer(C raw,C before,F history,C kernel,C A,C bias,F x,F ba) {
    int t=blockIdx.y,h=blockIdx.x,l=threadIdx.x,j=h*128+l;
    int i=t*12288+j;
    float p=t<3 ? before[t*8192+j] : raw[i-3*12288];
    float q=t<2 ? before[(t+1)*8192+j] : raw[i-2*12288];
    float r=t<1 ? before[2*8192+j] : raw[i-12288];
    float v=raw[i];
    C k=kernel+4*j;
    float a=silu(p*k[0]+q*k[1]+r*k[2]+v*k[3]);
    if (t+1==gridDim.y) {
        history[j]=q;
        history[8192+j]=r;
        history[16384+j]=v;
    }
    if (h<32) {
        a=a*rsqrtf(reduce(a*a)+1e-6f)*(h<16 ? rsqrtf(128.f) : 1.f);
        int base=Major ? (h*256+t)*128 : t*12288+h*128;
        if constexpr (Shared) {
            __shared__ float tile[128];
            tile[l]=a;
            __syncthreads();
            int logical=l/(16*W)*(16*W)+(l%W)*16+(l/W)%16;
            x[base+l]=tile[logical];
        } else {
            x[base+pack<W>(l)]=a;
        }
    } else {
        x[Major ? 256*4096+t*4096+j-4096 : i]=a;
    }
    if (j<32) {
        int b=t*64+j;
        float z=ba[b+32]+bias[j];
        ba[b]=sig(ba[b]);
        ba[b+32]=expf(A[j]*(z>20 ? z : log1pf(expf(z))));
    }
}

template<int W>
__device__ __forceinline__ void load(C p,int lane,float (&x)[4][2]) {
    static_assert(W==2 || W==4);
#pragma unroll
    for (int j=0;j<8/W;j++) {
        if constexpr (W==2) {
            float2 v=reinterpret_cast<const float2 *>(p)[16*j+lane];
            x[j][0]=v.x;
            x[j][1]=v.y;
        } else {
            float4 v=reinterpret_cast<const float4 *>(p)[16*j+lane];
            x[2*j][0]=v.x;
            x[2*j][1]=v.y;
            x[2*j+1][0]=v.z;
            x[2*j+1][1]=v.w;
        }
    }
}

template<int W,bool Major,int Unroll>
__global__ void reader(C __restrict__ x,C __restrict__ ab,F __restrict__ state,F __restrict__ output,int batch) {
    int first=(blockIdx.x*blockDim.x+threadIdx.x)/16*2;
    int h=first/128,lane=threadIdx.x%16;
    float v[2][4][2];
#pragma unroll
    for (int r=0;r<2;r++)
#pragma unroll
        for (int j=0;j<4;j++)
#pragma unroll
            for (int a=0;a<2;a++)
                v[r][j][a]=state[(first+r)*128+32*j+16*a+lane];

#pragma unroll Unroll
    for (int t=0;t<batch;t++) {
        C qk=x+(Major ? (h%16*256+t)*128 : t*12288+h%16*128);
        float q[4][2],k[4][2];
        load<W>(qk,lane,q);
        load<W>(qk+(Major ? 16*256*128 : 2048),lane,k);
        float beta=ab[t*64+h],decay=ab[t*64+h+32];
#pragma unroll
        for (int r=0;r<2;r++) {
            float pred[2]={},y[2]={};
#pragma unroll
            for (int j=0;j<4;j++)
#pragma unroll
                for (int a=0;a<2;a++) {
                    v[r][j][a]*=decay;
                    pred[a]+=v[r][j][a]*k[j][a];
                }
            C value=x+(Major ? (256+t)*4096 : t*12288+4096);
            float error=(value[first+r]-recurrent::sum<16>(pred))*beta;
#pragma unroll
            for (int j=0;j<4;j++)
#pragma unroll
                for (int a=0;a<2;a++) {
                    v[r][j][a]+=error*k[j][a];
                    y[a]+=v[r][j][a]*q[j][a];
                }
            float result=recurrent::sum<16>(y);
            if (!lane) output[t*4096+first+r]=result;
        }
    }
#pragma unroll
    for (int r=0;r<2;r++)
#pragma unroll
        for (int j=0;j<4;j++)
#pragma unroll
            for (int a=0;a<2;a++)
                state[(first+r)*128+32*j+16*a+lane]=v[r][j][a];
}
}
