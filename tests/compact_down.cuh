#pragma once
#include "../src/compact_down.cuh"

namespace compact_down {
#ifdef FOLD_ROUTES
template<int D>
__global__ void __launch_bounds__(128,3)
foldedPair(const List *g, const Schedule *idx, B w, C input, F out) {
    if (blockIdx.y>=idx->pairs) return;
    constexpr bool five = D==Q5K;
#ifdef FOLD_STORE
    constexpr int bits = 3;
#else
    constexpr int bits = 1;
#endif
    expertProduct<D,4,five,16,true,1,false,false,five?2:3,512,five?2:5,true,true,128,List,true,bits>(
        g,w,input,out,512,2048,five?352:420,true,idx->pair[blockIdx.y]);
}

template<int D>
void folded(const List *g, const Schedule *idx, B w, C input, F out) {
    constexpr bool five = D==Q5K;
    constexpr int singles = five ? 8 : 4;
    foldedPair<D><<<dim3(128,Schedule::maxPair),128>>>(g,idx,w,input,out);
    project<D,singles,8,five?3:4><<<dim3(512/singles,Schedule::maxSingle),128>>>(g,idx,w,input,out);
    C tail = input + (List::longRows-LongDownRows)*512*4;
    matrixExpert<D,8,five,4,true,1,true,false,five?2:3,512,five?2:5,true>
        <<<dim3(64,256),128>>>(g,w,tail,out,512,2048,five?352:420,true);
}
#endif

template<int D>
void run(int arm, const List *g, const Schedule *idx, B w, C input, F out) {
    switch (arm) {
        case 0: return launchActivatedDown<D>(nullptr,g,w,input,out,1536);
        case 1: return apply<D>(nullptr,g,idx,w,input,out);
        case 2: return apply<D,4,4>(nullptr,g,idx,w,input,out);
        case 3: return apply<D,2,4>(nullptr,g,idx,w,input,out);
    }
    require(false,"unknown down layout");
}
}
