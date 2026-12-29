#pragma once

// Reuse the gate's pair and single lists while their activated float4s
// are still consecutive. The separate one-to-four route tail is unchanged.
namespace compact_down {
using List = fusion_window::Six;
using Schedule = fusion_window::PanelSchedule<List>;

template<int D, int Rows, int Width, int Blocks>
__global__ void __launch_bounds__(128,Blocks)
project(const List *g, const Schedule *schedule, B w, C input, F out) {
    int i = blockIdx.y;
    if (i >= (Width==16 ? schedule->pairs : schedule->singles))
        return;
    unsigned tile = Width==16 ? schedule->pair[i] : schedule->single[i];
    constexpr bool five = D==Q5K;
    expertProduct<D,Rows,five,Width,true,1,false,false,five?2:3,512,five?2:5,true,true,128,List,true>(
        g,w,input,out,512,2048,five?352:420,true,tile);
}

template<int D>
__global__ void __launch_bounds__(128,3)
foldedPair(const List *g, const Schedule *idx, B w, C input, F out) {
    if (blockIdx.y>=idx->pairs) return;
    constexpr bool five = D==Q5K;
    constexpr int bits = 3;
    expertProduct<D,4,five,16,true,1,false,false,five?2:3,512,five?2:5,true,true,128,List,true,bits>(
        g,w,input,out,512,2048,five?352:420,true,idx->pair[blockIdx.y]);
}

template<int D, int Rows = 4, int Blocks = 3, bool FoldStore = false>
inline void apply(cudaStream_t s, const List *g, const Schedule *idx, B w, C input, F out) {
    static_assert(D==Q5K || D==Q6K);
    static_assert(Rows==4 || Rows==2);
    constexpr bool five = D==Q5K;
    constexpr int singles = five ? 8 : 4;
    if constexpr (FoldStore) {
        static_assert(Rows==4 && Blocks==3);
        foldedPair<D><<<dim3(128,Schedule::maxPair),128,0,s>>>(g,idx,w,input,out);
    } else {
        project<D,Rows,16,Blocks><<<dim3(512/Rows,Schedule::maxPair),128,0,s>>>(g,idx,w,input,out);
    }
    project<D,singles,8,five?3:4><<<dim3(512/singles,Schedule::maxSingle),128,0,s>>>(g,idx,w,input,out);
    C tail = input + (List::longRows-LongDownRows)*512*4;
    matrixExpert<D,8,five,4,true,1,true,false,five?2:3,512,five?2:5,true>
        <<<dim3(64,256),128,0,s>>>(g,w,tail,out,512,2048,five?352:420,true);
}
}
