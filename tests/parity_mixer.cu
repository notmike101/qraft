// Change the internal panel permutation only. Check in v147 layout on the host.
#define MIXER_PARITY_PANEL
#include "signed_mixer.cuh"

namespace packed_norm {
bool packedInput(int) { return true; }
bool writesGate(int) { return false; }

// The last warp of rows holds injection values and bypasses activation.
// A warp produces four columns across eight tokens. Flip the destination
// token, never the reduction tree or the ordinary 260-column record.
__global__ void __launch_bounds__(128,5)
parityDown(B w, const float4 *__restrict__ packed, F low, F panel) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.z*16+(threadIdx.x/32)*4;
    if (row >= 260) return;
    int first = blockIdx.y*8;
    float acc[8][4] = {};
    signedProduct<8192>(w,packed,260,lane,row,first,acc);
    float v[32];
#pragma unroll
    for (int i=0; i<32; ++i) v[i] = acc[i/4][i%4];
    float y = reduceScatter<16>(v,lane);
    int col = row+lane%4, token = first+lane/4;
    if (row < 256) {
        y = silu(y*.25f);
        int p = token ^ ((col & 30) >> 1);
        panel[(p/4*256+col)*4+p%4] = y;
    }
    low[token*260+col] = y;
}

// Four warps own the same four features in the four residual branches.
// Retire the gate in shared memory and read the normalized panel directly.
template<bool Planar>
__global__ void __launch_bounds__(128,4)
parityUp(B w, const float4 *__restrict__ panel, C packed, F output) {
    __shared__ __align__(8) float gain[4][64];
    int lane = threadIdx.x & 31, branch = threadIdx.x/32;
    int col = blockIdx.x*4;
    int first = blockIdx.y*16;
    float acc[16][4] = {};
    signedProduct<256>(w,panel,features,lane,branch*width+col,first,acc);
    float pair[2];
#pragma unroll
    for (int r=0; r<2; ++r) {
        float v[32];
#pragma unroll
        for (int i=0; i<32; ++i) v[i] = acc[i/2][(i%2)*2+r];
        pair[r] = sig(prompt_fold::finish<4>(v,lane));
    }
    if constexpr (Planar) {
        gain[branch][lane] = pair[0];
        gain[branch][lane+32] = pair[1];
    } else {
        reinterpret_cast<float2 *>(gain[branch])[lane] = make_float2(pair[0],pair[1]);
    }
    __syncthreads();
    int i = threadIdx.x;
    if (i < 64) {
        int p = first+i/4, k = col+i%4;
        float x = 0;
#pragma unroll
        for (int c=0; c<4; ++c)
            x += packed[(p/4*features+c*width+k)*4+p%4]*gain[c][Planar ? (i%2)*32+i/2 : i];
        output[p*width+k] = x*.25f;
    }
}

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    if (!arm)
        return applyFolded(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.y);
    auto packed = reinterpret_cast<float4 *>(a.plain);
    auto panel = reinterpret_cast<float4 *>(a.panel);
    normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
    dim3 down(1,b/8,17), up(width/4,b/16);
    if (arm==1) {
        signedDown<<<down,128>>>(w.down,packed,a.low,a.panel);
        signedUp<<<up,128>>>(w.up,panel,a.plain,a.y);
    } else {
        parityDown<<<down,128>>>(w.down,packed,a.low,a.panel);
        if (arm==2) parityUp<false><<<up,128>>>(w.up,panel,a.plain,a.y);
        else parityUp<true><<<up,128>>>(w.up,panel,a.plain,a.y);
    }
}
}
