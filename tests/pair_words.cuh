#pragma once
#include "../src/paired_prompt.cuh"

// Offline Q8 load-width test. Keep the original row, lane, accumulation
// order and output shuffle. Each word spans the same four groups of 32.
// The paired layout only moves the adjacent lane-owned words together.
namespace pair_words {
constexpr int arms = 10;

__global__ void repack(B src, Byte *dst, int pairs) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=32*pairs)
        return;
    int p = i/32, lane = i%32;
    auto q = reinterpret_cast<const unsigned *>(src);
    reinterpret_cast<uint2 *>(dst)[i] = make_uint2(q[p*64+lane],q[p*64+lane+32]);
    if (lane==0)
        reinterpret_cast<uint4 *>(dst+pairs*256)[p] = reinterpret_cast<const uint4 *>(src+pairs*256)[p];
}

template<int N>
void run(int arm, B original, B paired, C x, F y, F temp, int m, int batch) {
    if (!arm)
        return zipProjection<N,4,4,16,4,3,4>(nullptr,original,x,y,temp,m,batch);
    auto panel = reinterpret_cast<float4 *>(temp);
    zipPositions<4,N><<<dim3(N/256,batch/4),256>>>(x,panel);
    dim3 grid(4,batch/16,m/64);
    switch (arm) {
#define WORDS(ID,U,BLOCKS,PAIR,SCALES,BIAS) \
    case ID: twoWords<N,U,BLOCKS,PAIR,SCALES,BIAS><<<grid,128>>>(PAIR ? paired : original,panel,y,m); break
        WORDS(1,2,3,false,false,false);
        WORDS(2,2,3,false,true,false);
        WORDS(3,2,3,true,false,false);
        WORDS(4,2,3,true,true,false);
        WORDS(5,1,3,true,true,false);
        WORDS(6,1,4,true,true,false);
        WORDS(7,2,4,true,true,false);
        WORDS(8,2,3,true,true,true);
        WORDS(9,1,3,true,true,true);
#undef WORDS
    }
}
}
