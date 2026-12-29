// Measure block placement in the complete folded mixer. Every live warp
// retains the original eight positions, four outputs and reduction order.
#include "mixer_probe.cuh"

namespace packed_norm {
bool packedInput(int) { return true; }
bool writesGate(int) { return false; }

template<int Layout, int Tiles>
__global__ void __launch_bounds__(128,5)
placedDown(B w, const float4 *__restrict__ packed, F low, F panel) {
    int lane = threadIdx.x & 31, warp = threadIdx.x/32;
    int group, tile;
    if constexpr (Layout==1) {
        // Preserve the first 256 columns. Combine the injection quartets
        // from four position tiles into one block at the end of the grid.
        int block = blockIdx.x;
        bool tail = block >= 16*Tiles;
        group = tail ? 64 : block/Tiles*4+warp;
        tile = tail ? (block-16*Tiles)*4+warp : block%Tiles;
    } else {
        // Four warps read the same rows of weights. Vary which index
        // changes fastest between neighboring blocks.
        group = Layout==2 ? blockIdx.y : blockIdx.x;
        tile = (Layout==2 ? blockIdx.x : blockIdx.y)*4+warp;
    }
    if constexpr (Tiles%4!=0) {
        if (tile>=Tiles) return;
    }
    int row = 4*group, first = 8*tile;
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
void placed(int arm, B w, const float4 *packed, F low, F panel) {
    constexpr int groups = (Tiles+3)/4;
    if (arm==1)
        placedDown<1,Tiles><<<16*Tiles+groups,128>>>(w,packed,low,panel);
    else if (arm==2)
        placedDown<2,Tiles><<<dim3(groups,65),128>>>(w,packed,low,panel);
    else
        placedDown<3,Tiles><<<dim3(65,groups),128>>>(w,packed,low,panel);
}

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    if (!arm)
        return applyFolded(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.y);
    auto packed = reinterpret_cast<float4 *>(a.plain);
    auto panel = reinterpret_cast<float4 *>(a.panel);
    normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
    if (b==256) placed<32>(arm,w.down,packed,a.low,a.panel);
    else placed<30>(arm,w.down,packed,a.low,a.panel);
    upCombined<<<dim3(width/4,b/16),128>>>(w.up,panel,a.plain,a.y);
}
}
