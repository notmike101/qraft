#pragma once

// Eight chunks share the same tile arithmetic and scatter as six. Only
// the list capacity and dispatch counts differ. Use the caller's stream for graph capture.
namespace eight_window {
using G = RouteGroups<2048>;
using Pairs = fusion_window::PanelSchedule<G>;
struct Schedule {
    Pairs base;
    int quads;
};

__global__ void group(const G *g, Schedule *s) {
    quad_routes::buildGroups(g,s);
}

template<int T, int Width, int Blocks, int Unroll>
__global__ void __launch_bounds__(128,Blocks)
gateGrid(const G *g, const Schedule *s, B gate, B up, C x, F y) {
    int i = quad_routes::index<Width>(s);
    if (i>=0)
        routedProduct<T,4,T==Q5K,Width,true,true,128,Unroll,false,true,true,true>(
            g,gate,x,y,blockIdx.x,up,nullptr,i);
}

template<int T>
void gate(cudaStream_t stream, const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    gateGrid<T,32,2,1><<<dim3(64,Pairs::maxPair/2),128,0,stream>>>(g,s,w,up,panel,y);
    gateGrid<T,16,3,T==Q4K?2:1><<<dim3(64,256),128,0,stream>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128,0,stream>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(stream,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128,0,stream>>>(g,&s->base,w,up,panel,y);
}

template<int D, int Rows, int Width, int Blocks>
__global__ void __launch_bounds__(128,Blocks)
project(const G *g, const Pairs *s, B w, C input, F out) {
    int i = blockIdx.y;
    if (i >= (Width==16 ? s->pairs : s->singles)) return;
    unsigned tile = Width==16 ? s->pair[i] : s->single[i];
    constexpr bool five = D==Q5K;
    expertProduct<D,Rows,five,Width,true,1,false,false,five?2:3,512,five?2:5,true,true,128,G,true>(
        g,w,input,out,512,2048,five?352:420,true,tile);
}

template<int D>
void down(cudaStream_t stream, const G *g, const Pairs *idx, B w, C input, F out) {
    constexpr bool five = D==Q5K;
    constexpr int rows = five ? 8 : 4;
    project<D,4,16,3><<<dim3(128,Pairs::maxPair),128,0,stream>>>(g,idx,w,input,out);
    project<D,rows,8,five?3:4><<<dim3(512/rows,256),128,0,stream>>>(g,idx,w,input,out);
    C tail = input + (G::longRows-LongDownRows)*512*4;
    matrixExpert<D,8,five,4,true,1,true,false,five?2:3,512,five?2:5,true>
        <<<dim3(64,256),128,0,stream>>>(g,w,tail,out,512,2048,five?352:420,true);
}
}
