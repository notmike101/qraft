// Compare the same residual reads at three points in the gate calculation.
#include "mixer_probe.cuh"

namespace packed_norm {
bool packedInput(int) { return true; }
bool writesGate(int) { return false; }

__device__ __forceinline__ void residuals(C packed, int p, int k, float (&r)[4]) {
    if (threadIdx.x < 64) {
#pragma unroll
        for (int c=0; c<4; ++c)
            r[c] = packed[(p/4*features+c*width+k)*4+p%4];
    }
}

template<int Stage>
__global__ void __launch_bounds__(128,4)
earlyUp(B w, const float4 *__restrict__ panel, C packed, F output) {
    __shared__ float gain[4][64];
    int i = threadIdx.x, lane = i & 31, branch = i/32;
    int col = blockIdx.x*4, first = blockIdx.y*16;
    int p = first+i/4, k = col+i%4;
    float r[4];
    if constexpr (Stage==3) residuals(packed,p,k,r);
    float acc[16][4] = {};
    zipProducts<256,4,4,16,2,false,false>(w,panel,features,lane,branch*width+col,first,acc);
    if constexpr (Stage==2) residuals(packed,p,k,r);
#pragma unroll
    for (int j=0; j<2; ++j) {
        float v[32];
#pragma unroll
        for (int t=0; t<32; ++t) v[t] = acc[j*8+t/4][t%4];
        gain[branch][j*32+lane] = sig(prompt_fold::finish<3>(v,lane));
    }
    if constexpr (Stage==1) residuals(packed,p,k,r);
    __syncthreads();
    if (i < 64) {
        float x = 0;
#pragma unroll
        for (int c=0; c<4; ++c) x += r[c]*gain[c][i];
        output[p*width+k] = x*.25f;
    }
}

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    if (!arm)
        return applyFolded(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.y);
    auto packed = reinterpret_cast<float4 *>(a.plain);
    auto panel = reinterpret_cast<float4 *>(a.panel);
    normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
    downActivated<<<dim3(1,b/8,17),128>>>(w.down,packed,a.low,a.panel);
    dim3 grid(width/4,b/16);
    if (arm==1) earlyUp<1><<<grid,128>>>(w.up,panel,a.plain,a.y);
    if (arm==2) earlyUp<2><<<grid,128>>>(w.up,panel,a.plain,a.y);
    if (arm==3) earlyUp<3><<<grid,128>>>(w.up,panel,a.plain,a.y);
}
}
