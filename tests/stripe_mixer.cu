// Keep four warps on the same input tile. Vary how many neighboring
// blocks read it before advancing to the next eight positions.
#include "mixer_probe.cuh"

namespace packed_norm {
bool packedInput(int) { return true; }
bool writesGate(int) { return false; }

template<int Stripe, int Tiles>
__global__ void __launch_bounds__(128,5)
stripedDown(B w, const float4 *__restrict__ packed, F low, F panel) {
    int lane = threadIdx.x & 31;
    int block = blockIdx.x;
    int rank = block%Stripe + (block/(Stripe*Tiles))*Stripe;
    int tile = (block/Stripe)%Tiles;
    // On narrower stripes leave the last quartet in its original slot.
    if constexpr (Stripe!=17) {
        if (block>=16*Tiles) {
            rank = 16;
            tile = block-16*Tiles;
        }
    }
    int row = rank*16+(threadIdx.x/32)*4;
    if (row >= 260) return;
    int first = tile*8;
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

template<int Tiles>
void stripe(int arm, B w, const float4 *packed, F low, F panel) {
    if (arm==1)
        stripedDown<17,Tiles><<<17*Tiles,128>>>(w,packed,low,panel);
    else if (arm==2)
        stripedDown<4,Tiles><<<17*Tiles,128>>>(w,packed,low,panel);
    else
        stripedDown<8,Tiles><<<17*Tiles,128>>>(w,packed,low,panel);
}

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    if (!arm)
        return applyFolded(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.y);
    auto packed = reinterpret_cast<float4 *>(a.plain);
    auto panel = reinterpret_cast<float4 *>(a.panel);
    normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
    if (b==256) stripe<32>(arm,w.down,packed,a.low,a.panel);
    else stripe<30>(arm,w.down,packed,a.low,a.panel);
    upCombined<<<dim3(width/4,b/16),128>>>(w.up,panel,a.plain,a.y);
}
}
