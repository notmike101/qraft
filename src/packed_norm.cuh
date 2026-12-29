#pragma once
#include "zipped_prompt.cuh"

namespace packed_norm {
constexpr int features = 8192, branches = 4, width = 2048;

// One block processes the same branch across four adjacent positions.
// Keep the original eight terms per thread, then the same two XOR trees.
template<bool Plain>
__global__ void normalize(C x, C weight, float4 *packed, F plain) {
    __shared__ float partial[4][8];
    int i = threadIdx.x, lane = i%32, k = blockIdx.x%4;
    int row = blockIdx.x/4;
    float val[4][8], scale[4];
#pragma unroll
    for (int p=0; p<4; ++p) {
        float sum = 0;
#pragma unroll
        for (int j=0; j<8; ++j) {
            float v = x[(row*4+p)*features+k*width+j*256+i];
            val[p][j] = v;
            sum += v*v;
        }
        float s = warpSum(sum);
        if (!lane) partial[p][i/32] = s;
    }
    __syncthreads();
#pragma unroll
    for (int p=0; p<4; ++p) {
        float t = lane<8 ? partial[p][lane] : 0.f;
        scale[p] = rsqrtf(warpSum(t)/width+1e-6f);
    }
#pragma unroll
    for (int j=0; j<8; ++j) {
        int col = k*width+j*256+i;
        float w = weight[col], v[4];
#pragma unroll
        for (int p=0; p<4; ++p) {
            v[p] = val[p][j]*scale[p]*w;
            if constexpr (Plain)
                plain[(row*4+p)*features+col] = v[p];
        }
        packed[row*features+col] = make_float4(v[0],v[1],v[2],v[3]);
    }
}

__global__ void combine(const float4 *panel, C gate, F y) {
    int col = blockIdx.x*256+threadIdx.x, row = blockIdx.y;
    float acc[4] = {};
#pragma unroll
    for (int k=0; k<4; ++k) {
        int j = k*width+col;
        float4 v = panel[row*features+j];
        float values[] = {v.x,v.y,v.z,v.w};
#pragma unroll
        for (int p=0; p<4; ++p)
            acc[p] += values[p]*sig(gate[(row*4+p)*features+j]);
    }
#pragma unroll
    for (int p=0; p<4; ++p)
        y[(row*4+p)*width+col] = acc[p]*.25f;
}

__global__ void activatePositions(F low, float4 *packed) {
    int i = threadIdx.x, row = blockIdx.x;
    float v[4];
#pragma unroll
    for (int p=0; p<4; ++p) {
        int j = (row*4+p)*260+i;
        v[p] = silu(low[j]*.25f);
        low[j] = v[p];
    }
    packed[row*256+i] = make_float4(v[0],v[1],v[2],v[3]);
}

// The normalized float4 array stays live until combine. Only the
// intermediate 256-column panel reuses the idle routed scratch.
inline void apply(cudaStream_t s, int b, C x, C weight, B down, B up,
                  F normalized, F low, F scratch, F gate, F out) {
    auto packed = reinterpret_cast<float4 *>(normalized);
    auto panel = reinterpret_cast<float4 *>(scratch);
    normalize<false><<<b,256,0,s>>>(x,weight,packed,nullptr);
    zippedPrompt<8192,4,4,8,2,5,false><<<dim3(1,b/8,17),128,0,s>>>(down,packed,low,260);
    activatePositions<<<b/4,256,0,s>>>(low,panel);
    zippedPrompt<256,4,4,16,2,4,false><<<dim3(4,b/16,128),128,0,s>>>(up,panel,gate,8192);
    combine<<<dim3(8,b/4),256,0,s>>>(packed,gate,out);
}
}
