// Test folded residual projections with the packed v105 normalization.
// Keep activation and branch order. Each arm adds exactly one change.
#include "mixer_probe.cuh"

namespace packed_norm {
bool packedInput(int) { return true; }
bool writesGate(int arm) { return arm != 3; }

// Equivalent to prompt_fold::pack<256,260,3> after SiLU. Each element
// still has one owner in low, including when the two quartets exchange.
__global__ void activateFolded(F low, float4 *panel) {
    int col = threadIdx.x;
    int flip = (col & 28) >> 2;
    float v[4];
#pragma unroll
    for (int p=0; p<4; ++p) {
        int j = ((blockIdx.x*4+p)^flip)*260+col;
        v[p] = silu(low[j]*.25f);
        low[j] = v[p];
    }
    panel[blockIdx.x*256+col] = make_float4(v[0],v[1],v[2],v[3]);
}

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    if (!arm)
        return apply(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.gate,a.y);
    if (arm==3)
        return applyFolded(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.y);
    auto packed = reinterpret_cast<float4 *>(a.plain);
    auto panel = reinterpret_cast<float4 *>(a.panel);
    normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
    if (arm==1) {
        zippedPrompt<8192,4,4,8,2,5,false><<<dim3(1,b/8,17),128>>>(w.down,packed,a.low,260);
        activateFolded<<<b/4,256>>>(a.low,panel);
    } else {
        downActivated<<<dim3(1,b/8,17),128>>>(w.down,packed,a.low,a.panel);
    }
    prompt_fold::projection<256,16,2,4,false,3><<<dim3(4,b/16,128),128>>>(w.up,panel,a.gate,features);
    combine<<<dim3(8,b/4),256>>>(packed,a.gate,a.y);
}
}
