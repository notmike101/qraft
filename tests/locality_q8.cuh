#pragma once
#include "replay_products.cuh"

// Direct packed reads, unchanged dot products and original scatter. Compare
// one, six and twelve warps per input tile with the normal four-warp layout.
namespace local_q8 {
template<int N,int Mode>
__global__ void __launch_bounds__((Mode==1 ? 128 : Mode==2 ? 192 : 384),(Mode==1 ? 3 : Mode==2 ? 2 : 1))
product(B w, const float4 *__restrict__ x, F y, int m) {
    constexpr int warps = Mode==1 ? 4 : Mode==2 ? 6 : 12;
    const int lane = threadIdx.x%32, warp = threadIdx.x/32;
    const int tile = blockIdx.z*gridDim.x+blockIdx.x;
    const int row = Mode==1 ? tile*4 : (tile*warps+warp)*4;
    const int first = Mode==1 ? (blockIdx.y*4+warp)*16 : blockIdx.y*16;
    // Query and output rows need a partial 96-row stripe. All columns
    // in a warp stay live together. No inter-warp communication.
    if constexpr (Mode!=1) {
        if (row>=m) return;
    }
    float acc[16][4] = {};
    zipProducts<N,4,4,16,4,false,false>(w,x,m,lane,row,first,acc);
#pragma unroll
    for (int offset=0; offset<64; offset+=32) {
        float v[32];
#pragma unroll
        for (int j=0; j<32; ++j) v[j]=acc[(offset+j)/4][j%4];
        y[(first+(offset+lane)/4)*m+row+lane%4] = reduceScatter<16>(v,lane);
    }
}

template<int Mode>
void launch(const replay::Product &p) {
    constexpr int threads = Mode==1 ? 128 : Mode==2 ? 192 : 384;
    dim3 grid = Mode==1 ? dim3(16,4,p.m/64) : dim3(Mode==2 ? 4 : 2,16,(p.m+95)/96);
    if (p.n==2048)
        product<2048,Mode><<<grid,threads>>>(p.w,p.x,p.y,p.m);
    else
        product<4096,Mode><<<grid,threads>>>(p.w,p.x,p.y,p.m);
}
} // namespace local_q8
