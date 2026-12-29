#pragma once
#include "packed_norm.cuh"
#include "folded_prompt.cuh"

namespace packed_norm {
// The last warp of rows holds injection values and bypasses activation.
// A warp produces four columns across eight tokens. Flip the destination
// token, never the reduction tree or the ordinary 260-column record.
__global__ void __launch_bounds__(128,5)
downActivated(B w, const float4 *__restrict__ packed, F low, F panel) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.z*16+(threadIdx.x/32)*4;
    if (row >= 260) return;
    int first = blockIdx.y*8;
    float acc[8][4] = {};
    zipProducts<8192,4,4,8,2,false,false>(w,packed,260,lane,row,first,acc);
    float v[32];
#pragma unroll
    for (int i=0; i<32; ++i) v[i] = acc[i/4][i%4];
    float y = reduceScatter<16>(v,lane);
    int col = row+lane%4, token = first+lane/4;
    if (row < 256) {
        y = silu(y*.25f);
        int p = token ^ ((col & 28) >> 2);
        panel[(p/4*256+col)*4+p%4] = y;
    }
    low[token*260+col] = y;
}

// Four warps own the same four features in the four residual branches.
// Retire the gate in shared memory and read the normalized panel directly.
__global__ void __launch_bounds__(128,4)
upCombined(B w, const float4 *__restrict__ panel, C packed, F output) {
    __shared__ float gain[4][64];
    int lane = threadIdx.x & 31, branch = threadIdx.x/32;
    int col = blockIdx.x*4;
    int first = blockIdx.y*16;
    float acc[16][4] = {};
    zipProducts<256,4,4,16,2,false,false>(w,panel,features,lane,branch*width+col,first,acc);
#pragma unroll
    for (int j=0; j<2; ++j) {
        float v[32];
#pragma unroll
        for (int i=0; i<32; ++i) v[i] = acc[j*8+i/4][i%4];
        gain[branch][j*32+lane] = sig(prompt_fold::finish<3>(v,lane));
    }
    __syncthreads();
    int i = threadIdx.x;
    if (i < 64) {
        int p = first+i/4, k = col+i%4;
        float x = 0;
#pragma unroll
        for (int c=0; c<4; ++c)
            x += packed[(p/4*features+c*width+k)*4+p%4]*gain[c][i];
        output[p*width+k] = x*.25f;
    }
}

// Consume the folded activation on the same stream. Only the 260-column
// record and the mixed result escape this operation.
inline void applyFolded(cudaStream_t s, int b, C x, C weight, B down, B up,
                        F normalized, F low, F scratch, F out) {
    auto packed = reinterpret_cast<float4 *>(normalized);
    auto panel = reinterpret_cast<float4 *>(scratch);
    normalize<false><<<b,256,0,s>>>(x,weight,packed,nullptr);
    downActivated<<<dim3(1,b/8,17),128,0,s>>>(down,packed,low,scratch);
    upCombined<<<dim3(width/4,b/16),128,0,s>>>(up,panel,normalized,out);
}
}
