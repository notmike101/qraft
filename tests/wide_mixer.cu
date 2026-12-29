// Test both directions of operand reuse in the folded down projection.
// All paths retain the original normalization and four-branch combination.
#include "mixer_probe.cuh"

namespace packed_norm {
bool packedInput(int) { return true; }
bool writesGate(int) { return false; }

template<int Rows, int Positions>
__device__ __forceinline__ void finishDownTile(B w, const float4 *packed, F low, F panel, int row, int first) {
    int lane = threadIdx.x&31;
    float acc[Positions][Rows] = {};
    zipProducts<8192,4,Rows,Positions,2,false,false>(w,packed,260,lane,row,first,acc);
#pragma unroll
    for (int offset=0;offset<Rows*Positions;offset+=32) {
        float v[32];
#pragma unroll
        for (int i=0;i<32;i++) v[i] = acc[(offset+i)/Rows][i%Rows];
        float y = reduceScatter<16>(v,lane);
        int col = row+lane%Rows, token = first+(offset+lane)/Rows;
        if (row<256) {
            y = silu(y*.25f);
            int p = token ^ ((col&28)>>2);
            panel[(p/4*256+col)*4+p%4] = y;
        }
        low[token*260+col] = y;
    }
}

template<int Rows,int Positions,int Blocks>
__global__ void __launch_bounds__(128,Blocks)
wideDown(B w, const float4 *__restrict__ packed, F low, F panel) {
    static_assert(Rows*Positions==64 && (Rows==4 || Rows==8));
    int row = (blockIdx.z*4+threadIdx.x/32)*Rows;
    int first = blockIdx.y*Positions;
    if (row>=260) return;
    if constexpr (Rows==8) {
        // The four injection columns form a final short tile.
        if (row==256) {
            finishDownTile<4,8>(w,packed,low,panel,row,first);
            return;
        }
    }
    finishDownTile<Rows,Positions>(w,packed,low,panel,row,first);
}

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    if (!arm)
        return applyFolded(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.y);
    auto packed = reinterpret_cast<float4 *>(a.plain);
    auto panel = reinterpret_cast<float4 *>(a.panel);
    normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
    if (arm==1)
        wideDown<4,16,3><<<dim3(1,b/16,17),128>>>(w.down,packed,a.low,a.panel);
    else if (arm==2)
        wideDown<4,16,4><<<dim3(1,b/16,17),128>>>(w.down,packed,a.low,a.panel);
    else
        wideDown<8,8,3><<<dim3(1,b/8,9),128>>>(w.down,packed,a.low,a.panel);
    upCombined<<<dim3(width/4,b/16),128>>>(w.up,panel,a.plain,a.y);
}
}
