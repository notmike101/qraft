#pragma once
#include "prompt_math.cuh"

namespace shared_strip {
constexpr int batch=2048, width=2048, hidden=512;
constexpr int panel=batch*width, matrix=batch*hidden;

// Equivalent to swiglu followed by zipPositions<4,512>. All four inputs
// in each lane are read before writing into the retired input panel.
__global__ void activatePack(C gate,C up,float4 *x) {
    int col=blockIdx.x*256+threadIdx.x;
    int p=blockIdx.y*hidden*4+col;
    float v[4];
#pragma unroll
    for (int i=0;i<4;++i)
        v[i]=silu(gate[p+i*hidden])*up[p+i*hidden];
    x[blockIdx.y*hidden+col]=make_float4(v[0],v[1],v[2],v[3]);
}
}
