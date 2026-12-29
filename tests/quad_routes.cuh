#pragma once
#include "../src/quad_gate.cuh"

namespace quad_routes {
constexpr int arms = 6;
#ifdef FOLD_STORE
template<int T, int Width, int Blocks, int Unroll>
__global__ void __launch_bounds__(128,Blocks)
storeGrid(const G *g, const Schedule *s, B gate, B up, C x, F y) {
    int i = index<Width>(s);
    if (i<0) return;
    routedProduct<T,4,T==Q5K,Width,true,true,128,Unroll,false,true,true,true,G,C,true>(
        g,gate,x,y,blockIdx.x,up,nullptr,i);
}

template<int T>
void storeGate(const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    storeGrid<T,32,2,1><<<dim3(64,maxQuad),128>>>(g,s,w,up,panel,y);
    storeGrid<T,16,3,T==Q4K?2:1><<<dim3(64,256),128>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(nullptr,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128>>>(g,&s->base,w,up,panel,y);
}
#endif

template<int T>
void gate(int arm, const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    if (arm!=2 && arm!=3)
        return fusion_window::delayed<T>(nullptr,g,&s->base,w,up,x,panel,y);
    if (arm==2)
        return apply<T>(nullptr,g,s,w,up,x,panel,y);
    apply<T,2>(nullptr,g,s,w,up,x,panel,y);
}

template<int D, int Rows, int Width, int Blocks>
__global__ void __launch_bounds__(128,Blocks)
downGrid(const G *g, const Schedule *s, B w, C x, F y) {
    int i = index<Width>(s);
    if (i<0) return;
    constexpr bool five = D==Q5K;
    expertProduct<D,Rows,five,Width,true,1,false,false,five?2:3,512,five?2:5,true,true,128,G,true>(
        g,w,x,y,512,2048,five?352:420,true,i);
}

template<int D>
void down(int arm, const G *g, const Schedule *s, B w, C x, F y) {
    if (arm!=4 && arm!=5)
        return compact_down::apply<D>(nullptr,g,&s->base,w,x,y);
    if (arm==4)
        downGrid<D,4,32,2><<<dim3(128,maxQuad),128>>>(g,s,w,x,y);
    else
        downGrid<D,2,32,3><<<dim3(256,maxQuad),128>>>(g,s,w,x,y);
    downGrid<D,4,16,3><<<dim3(128,256),128>>>(g,s,w,x,y);
    constexpr bool five = D==Q5K;
    constexpr int rows = five ? 8 : 4;
    compact_down::project<D,rows,8,five?3:4><<<dim3(512/rows,256),128>>>(g,&s->base,w,x,y);
    C tail = x + (G::longRows-LongDownRows)*512*4;
    matrixExpert<D,8,five,4,true,1,true,false,five?2:3,512,five?2:5,true>
        <<<dim3(64,256),128>>>(g,w,tail,y,512,2048,five?352:420,true);
}
}
