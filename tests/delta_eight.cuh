#pragma once
#include "../src/lane_delta.cuh"

// One 8-lane group holds the original partials at offsets 0,8,16,24.
// Keep both the four-term dot and the ordered XOR tree from deltaGroup.
namespace delta_eight {
__device__ __forceinline__ void get(C x,int lane,float (&v)[4][4]) {
#pragma unroll
    for (int side=0;side<2;side++) {
        float part[4][2];
        lane_delta::load<4>(x,lane+8*side,part);
#pragma unroll
        for (int j=0;j<4;j++) {
            v[j][side]=part[j][0];
            v[j][side+2]=part[j][1];
        }
    }
}

template<int Rows,int Unroll>
__global__ void step(C __restrict__ x,C __restrict__ ab,F __restrict__ state,F __restrict__ output,int batch) {
    const int first=(blockIdx.x*blockDim.x+threadIdx.x)/8*Rows;
    const int h=first/128,lane=threadIdx.x%8;
    float v[Rows][4][4];
#pragma unroll
    for (int r=0;r<Rows;r++)
#pragma unroll
        for (int j=0;j<4;j++)
#pragma unroll
            for (int a=0;a<4;a++)
                v[r][j][a]=state[(first+r)*128+32*j+8*a+lane];
#pragma unroll Unroll
    for (int t=0;t<batch;t++) {
        C qk=x+t*12288+h%16*128;
        float q[4][4],k[4][4];
        get(qk,lane,q);
        get(qk+2048,lane,k);
        float beta=ab[t*64+h],decay=ab[t*64+h+32];
#pragma unroll
        for (int r=0;r<Rows;r++) {
            float pred[4]={},y[4]={};
#pragma unroll
            for (int j=0;j<4;j++)
#pragma unroll
                for (int a=0;a<4;a++) {
                    v[r][j][a]*=decay;
                    pred[a]+=v[r][j][a]*k[j][a];
                }
            float error=(x[t*12288+4096+first+r]-recurrent::sum<8>(pred))*beta;
#pragma unroll
            for (int j=0;j<4;j++)
#pragma unroll
                for (int a=0;a<4;a++) {
                    v[r][j][a]+=error*k[j][a];
                    y[a]+=v[r][j][a]*q[j][a];
                }
            float result=recurrent::sum<8>(y);
            if (!lane) output[t*4096+first+r]=result;
        }
    }
#pragma unroll
    for (int r=0;r<Rows;r++)
#pragma unroll
        for (int j=0;j<4;j++)
#pragma unroll
            for (int a=0;a<4;a++)
                state[(first+r)*128+32*j+8*a+lane]=v[r][j][a];
}
}
