#pragma once
#include <cuda_pipeline.h>
#ifdef BALANCED_GATE
#include "balanced_gate.cuh"
#endif

namespace stage_quads {
using namespace quad_routes;

// Eight input float4 panels span the 32 routes of one expert. All warps
// consume the same activations but independent rows of the weight matrix.
template<int Threads, int Steps, int Buffers>
struct Panel {
    static_assert(Buffers>=2 && 8%Steps==0 && Steps*256%Threads==0);
    static constexpr int vectors = Steps*256;
    const float4 *src;
    float4 *shared;

    __device__ __forceinline__ void issue(int group) {
        // Keep the group count uniform for the final waits. Empty commits
        // at the end do not touch the adjacent tile.
        if (group<64/Steps) {
#pragma unroll
            for (int b=0;b<vectors;b+=Threads) {
                int i = b+threadIdx.x;
                int index = i/(Steps*32)*2048 + group*Steps*32 + i%(Steps*32);
                __pipeline_memcpy_async(shared+(group%Buffers)*vectors+i,src+index,16);
            }
        }
        __pipeline_commit();
    }
    __device__ __forceinline__ void prime() {
#pragma unroll
        for (int b=0;b<Buffers-1;++b) issue(b);
    }
    __device__ __forceinline__ void advance(int k, int j) {
        if (j%Steps==0) {
            __pipeline_wait_prior(Buffers-2);
            // The rendezvous also releases the previous panel for reuse.
            __syncthreads();
            issue((8*k+j)/Steps+Buffers-1);
        }
    }
    __device__ __forceinline__ float4 read(int k, int j, int i, int lane) {
        int group = (8*k+j)/Steps;
        return shared[(group%Buffers)*vectors+(i*Steps+j%Steps)*32+lane];
    }
};

template<int T, int Threads, int Steps, int Buffers>
__global__ void __launch_bounds__(Threads,256/Threads)
stagedGate(const G *g, const Schedule *s, B w, B up, C x, F y) {
    int idx = index<32>(s);
    if (idx<0) return;
    using Stage = Panel<Threads,Steps,Buffers>;
    __shared__ float4 storage[Stage::vectors*Buffers];
    Stage p{reinterpret_cast<const float4 *>(x)+2*idx*2048,storage};
    p.prime();
    routedProduct<T,4,T==Q5K,32,true,true,Threads,1,false,true,true,true>(
        g,w,p,y,blockIdx.x,up,nullptr,idx);
}

template<int T>
void apply(int arm, const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    if (!arm) return quad_routes::apply<T>(nullptr,g,s,w,up,x,panel,y);
#ifdef BALANCED_GATE
    if (arm==1)
        directGate<T,false><<<dim3(32,maxQuad),256>>>(g,s,w,up,panel,y);
    else if (arm==2)
        stagedGate<T,256,4,2><<<dim3(32,maxQuad),256>>>(g,s,w,up,panel,y);
    else
        directGate<T,true><<<dim3(32,maxQuad),256>>>(g,s,w,up,panel,y);
#else
    if (arm==1)
        stagedGate<T,128,2,2><<<dim3(64,maxQuad),128>>>(g,s,w,up,panel,y);
    else if (arm==2)
        stagedGate<T,128,4,2><<<dim3(64,maxQuad),128>>>(g,s,w,up,panel,y);
    else if (arm==3)
        stagedGate<T,256,4,2><<<dim3(32,maxQuad),256>>>(g,s,w,up,panel,y);
    else
        stagedGate<T,256,4,3><<<dim3(32,maxQuad),256>>>(g,s,w,up,panel,y);
#endif
    gateGrid<T,4,16,3,T==Q4K?2:1><<<dim3(64,256),128>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(nullptr,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128>>>(g,&s->base,w,up,panel,y);
}
}
