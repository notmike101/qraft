#pragma once
#include "../src/linear.cuh"

namespace taps {
template<int Threads>
__global__ void channels(F x, F hist, C weights, int batch) {
    int j = threadIdx.x + blockIdx.x * Threads;
    float h[3], f[4];
    for (int i=0;i<3;i++) h[i]=hist[i*8192+j];
    for (int i=0;i<4;i++) f[i]=weights[j*4+i];
    for (int t=0;t<batch;t++) {
        int idx=t*12288+j;
        float v=x[idx];
        x[idx]=silu(h[0]*f[0]+h[1]*f[1]+h[2]*f[2]+v*f[3]);
        h[0]=h[1];
        h[1]=h[2];
        h[2]=v;
    }
    for (int i=0;i<3;i++) hist[i*8192+j]=h[i];
}

// Each CTA advances a head for a short strip of time. Initial taps
// come from immutable rows. Only the last strip publishes the history.
template<int Steps>
__global__ void strip(C raw, C before, F history, C weights, C A, C bias, F x, F ba) {
    int t=blockIdx.y*Steps, h=blockIdx.x, l=threadIdx.x, j=h*128+l;
    int i=t*12288+j;
    float p=t<3 ? before[t*8192+j] : raw[i-3*12288];
    float q=t<2 ? before[(t+1)*8192+j] : raw[i-2*12288];
    float r=t<1 ? before[2*8192+j] : raw[i-12288];
    float4 k=reinterpret_cast<const float4 *>(weights)[j];
#pragma unroll
    for (int u=0;u<Steps;u++) {
        int pos=i+u*12288;
        float v=raw[pos];
        float a=silu(p*k.x+q*k.y+r*k.z+v*k.w);
        if (h<32)
            a=a*rsqrtf(reduce(a*a)+1e-6f)*(h<16 ? rsqrtf(128.f) : 1.f);
        x[pos]=a;
        if (j<32) {
            int b=(t+u)*64+j;
            float z=ba[b+32]+bias[j];
            ba[b]=sig(ba[b]);
            ba[b+32]=expf(A[j]*(z>20 ? z : log1pf(expf(z))));
        }
        p=q;
        q=r;
        r=v;
    }
    if (blockIdx.y+1==gridDim.y) {
        history[j]=p;
        history[8192+j]=q;
        history[16384+j]=r;
    }
}
}
