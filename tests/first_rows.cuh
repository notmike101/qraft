#pragma once
#include "../src/zipped_prompt.cuh"

// Only reuse a row after checking every FP32 bit. A first-word collision
// can waste an opportunity, never alias distinct activations.
namespace first_rows {
constexpr int batch=256, n=2048, m=12288, tile=16;
struct Plan {
    int parent[batch], compact[batch], slot[batch], count;
};

__global__ void match(C input,Plan *plan) {
    int t=blockIdx.x, i=threadIdx.x;
    auto u=reinterpret_cast<const unsigned *>(input);
    __shared__ int first;
    if (!i) first=t;
    __syncthreads();
    if (i<t && u[i*n]==u[t*n]) atomicMin(&first,i);
    __syncthreads();
    int other=first;
    bool same=true;
    if (other!=t) {
#pragma unroll
        for (int k=0;k<n;k+=batch)
            same &= u[t*n+k+i]==u[other*n+k+i];
    }
    int equal=__syncthreads_and(same);
    if (!i) plan->parent[t]=equal ? other : t;
}

// Publish indices for the representative positions and map every original
// position to one such row. One warp handles eight consecutive batches of 32.
__global__ void index(Plan *plan) {
    int lane=threadIdx.x;
    int offset=0;
    unsigned before=(1u<<lane)-1;
    for (int i=lane;i<batch;i+=32) {
        bool keep=plan->parent[i]==i;
        unsigned mask=__ballot_sync(0xffffffff,keep);
        if (keep) {
            int s=offset+__popc(mask & before);
            plan->compact[s]=i;
            plan->slot[i]=s;
        }
        offset+=__popc(mask);
    }
    if (!lane) plan->count=offset;
    __syncwarp();
    for (int i=lane;i<batch;i+=32) {
        int p=plan->parent[i];
        if (i!=p) plan->slot[i]=plan->slot[p];
    }
}

__global__ void pack(C input,const Plan *plan,float4 *dst) {
    int p=blockIdx.y*4, i=blockIdx.x*256+threadIdx.x;
    int count=plan->count;
    if (p>=((count+15)&~15)) return;
    float v[4];
#pragma unroll
    for (int j=0;j<4;++j)
        v[j]=input[plan->compact[min(p+j,count-1)]*n+i];
    dst[blockIdx.y*n+i]=make_float4(v[0],v[1],v[2],v[3]);
}

// Use fixed grids compatible with graph replay. In the direct variant
// each warp writes to the original representative position.
template<bool Direct>
__global__ void __launch_bounds__(128,3)
project(B weights,const float4 *__restrict__ x,F y,const Plan *plan) {
    int first=blockIdx.y*tile;
    if (first>=plan->count) return;
    int lane=threadIdx.x&31;
    int row=(blockIdx.z*gridDim.x+blockIdx.x)*16+threadIdx.x/32*4;
    float acc[tile][4]={};
    zipProducts<n,4,4,tile,4,false,false>(weights,x,m,lane,row,first,acc);
#pragma unroll
    for (int offset=0;offset<64;offset+=32) {
        float vals[32];
#pragma unroll
        for (int j=0;j<32;++j) vals[j]=acc[(offset+j)/4][j%4];
        float value=reduceScatter<16>(vals,lane);
        int t=first+(offset+lane)/4;
        if constexpr (Direct) {
            if (t<plan->count) y[plan->compact[t]*m+row+lane%4]=value;
        } else y[t*m+row+lane%4]=value;
    }
}

template<bool Direct>
__global__ void scatter(const Plan *plan,const float4 *src,float4 *dst) {
    int t=blockIdx.y;
    if (Direct && plan->parent[t]==t) return;
    int k=blockIdx.x*256+threadIdx.x;
    int source=Direct?plan->parent[t]:plan->slot[t];
    dst[t*(m/4)+k]=src[source*(m/4)+k];
}

constexpr int packed=batch*n, outputs=batch*m;
static_assert((packed+outputs)*sizeof(float)+sizeof(Plan)<=batch*16384*sizeof(float));

template<bool Direct>
void apply(cudaStream_t s,B weights,C input,F y,F scratch) {
    auto x=reinterpret_cast<float4 *>(scratch);
    auto plan=reinterpret_cast<Plan *>(scratch+packed+outputs);
    F tmp=Direct?y:scratch+packed;
    match<<<batch,batch,0,s>>>(input,plan);
    index<<<1,32,0,s>>>(plan);
    pack<<<dim3(8,64),256,0,s>>>(input,plan,x);
    project<Direct><<<dim3(4,16,192),128,0,s>>>(weights,x,tmp,plan);
    scatter<Direct><<<dim3(12,batch),256,0,s>>>(plan,reinterpret_cast<float4 *>(tmp),
                                               reinterpret_cast<float4 *>(y));
}
}
