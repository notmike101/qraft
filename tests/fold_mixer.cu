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

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    if (!arm)
        return apply(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.gate,a.y);
    auto packed = reinterpret_cast<float4 *>(a.plain);
    auto panel = reinterpret_cast<float4 *>(a.panel);
    normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
    if (arm==1) {
        zippedPrompt<8192,4,4,8,2,5,false><<<dim3(1,b/8,17),128>>>(w.down,packed,a.low,260);
        activateFolded<<<b/4,256>>>(a.low,panel);
    } else {
        downActivated<<<dim3(1,b/8,17),128>>>(w.down,packed,a.low,a.panel);
    }
    if (arm==3) {
        upCombined<<<dim3(width/4,b/16),128>>>(w.up,panel,a.plain,a.y);
    } else {
        prompt_fold::projection<256,16,2,4,false,3><<<dim3(4,b/16,128),128>>>(w.up,panel,a.gate,features);
        combine<<<dim3(8,b/4),256>>>(packed,a.gate,a.y);
    }
}
}
