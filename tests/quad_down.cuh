#pragma once

// Probe only. The v147 gate already puts both pair indices for a quad
// first. Reuse its exact layout, including the packed activation panels.
namespace quad_down {
using namespace eight_window;

template<int Rows, int Width, int Blocks>
__global__ void __launch_bounds__(128,Blocks)
wideGrid(const G *g, const Schedule *s, B w, C x, F y) {
    int tile = quad_routes::index<Width>(s);
    if (tile<0) return;
    expertProduct<Q6K,Rows,false,Width,true,1,false,false,3,512,5,true,true,128,G,true>(
        g,w,x,y,512,2048,420,true,tile);
}

inline void apply(int rows, const G *g, const Schedule *s, B w, C x, F y) {
    if (rows==2)
        wideGrid<2,32,3><<<dim3(256,Pairs::maxPair/2),128>>>(g,s,w,x,y);
    else
        wideGrid<4,32,2><<<dim3(128,Pairs::maxPair/2),128>>>(g,s,w,x,y);
    wideGrid<4,16,3><<<dim3(128,256),128>>>(g,s,w,x,y);
    project<Q6K,4,8,4><<<dim3(128,256),128>>>(g,&s->base,w,x,y);
    C tail = x + (G::longRows-LongDownRows)*512*4;
    matrixExpert<Q6K,8,false,4,true,1,true,false,3,512,5,true>
        <<<dim3(64,256),128>>>(g,w,tail,y,512,2048,420,true);
}

// Three cyclic rotations in each direction. Every arm runs twice in
// every slot, and three times ahead of each other arm per six passes.
inline int choose(int pass, int slot, int seed) {
    constexpr int arms[] = {0,2,4};
    int k = (pass+seed)%6;
    return arms[(k+(k<3 ? slot : 3-slot))%3];
}
}
