#pragma once
#include "grouped.cuh"

// Independent of the generated answers. scheduleTails leaves consecutive
// 5-8 route tiles of a given expert next to one another. Pairs are safe when
// at least 13 rows remain, including at offset zero in a partial expert.
constexpr int GateStageRows = LongDownRows + 256;
constexpr int GateStageFloats = GateStageRows * 2048 * 4;
constexpr int WindowGateFloats = (WindowLongRows + 256) * 2048 * 4;
constexpr int WindowTailOffset = (WindowLongRows - LongDownRows) * 2048 * 4;

template<bool Long, bool Short, class G>
__global__ void stageGate(const G *g, C x, float4 *dst) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int group = blockIdx.y + (Long ? 0 : LongDownRows);
    bool tail = Short && (!Long || group >= LongDownRows);
    int index = tail ? group - LongDownRows : group / 2;
    if (index >= (tail ? g->shortCount : g->used))
        return;
    Tile tile = g->list[tail ? G::last - index : index];
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int pos = (tail ? 0 : 4 * (group % 2)) + i;
        int row = pos < tile.size ? g->rows[tile.expert][tile.offset + pos] / 8 : 0;
        v[i] = x[row * 2048 + col];
    }
    dst[group * 2048 + col] = make_float4(v[0], v[1], v[2], v[3]);
}

template<bool Long, bool Short, class G>
inline void stageGateRows(cudaStream_t s, const G *g, C x, F tmp) {
    static_assert(Long || Short);
    constexpr int groups = (Long ? LongDownRows : 0) + (Short ? 256 : 0);
    stageGate<Long,Short><<<dim3(8,groups),256,0,s>>>(g,x,reinterpret_cast<float4 *>(tmp));
}

template<class G>
inline void stageGateWindow(cudaStream_t s, const G *g, C x, F tmp, bool tails) {
    stageGate<true,false><<<dim3(8,G::longRows),256,0,s>>>(g,x,reinterpret_cast<float4 *>(tmp));
    if (tails)
        stageGateRows<false,true>(s,g,x,tmp+(G::longRows-LongDownRows)*2048*4);
}

// The projection scratch is shared between gate and up. The packed route
// order is unchanged, so the down projection can reuse the very same lists.
template<int T, class G>
inline void projectGateRows(cudaStream_t s, const G *g, B w, C x, C panel, F y, int b) {
    static_assert(T == Q4K || T == Q5K);
    if constexpr (T == Q4K) {
        routedTile<T,4,3,false,16,true,true,128,2><<<dim3(32,b+96),128,0,s>>>(g,w,panel,y);
        routedTile<T,8,2,false,8,true,true><<<dim3(16,b+96),128,0,s>>>(g,w,panel,y);
        matrixExpert<T,8,true,4,true,1,true,false,1,2048,2>
            <<<dim3(16,256),128,0,s>>>(g,w,x,y,2048,512,1152,false);
    } else {
        routedTile<T,4,3,true,16,true,true><<<dim3(32,b+96),128,0,s>>>(g,w,panel,y);
        routedTile<T,4,4,false,8,true,true><<<dim3(32,b+96),128,0,s>>>(g,w,panel,y);
        C tail = b >= 512 ? panel + (G::longRows-LongDownRows)*2048*4 : panel;
        routedTile<T,8,4,false,4,true><<<dim3(16,256),128,0,s>>>(g,w,tail,y);
    }
}
