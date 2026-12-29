#pragma once
// The compact lists retain their full capacity. A physical block visits
// additional indices a grid apart whenever the actual schedule needs it.
namespace stride_grid {
using quad_routes::G;
using quad_routes::Schedule;
using quad_routes::Pairs;

template<int T,int Width,int Blocks,int Unroll>
__global__ void __launch_bounds__(128,Blocks)
gateLoop(const G *g,const Schedule *s,B w,B up,C x,F y) {
    int first = Width==32 ? 0 : 2*s->quads;
    int end = Width==32 ? s->quads : s->base.pairs;
    for (int i=first+blockIdx.y;i<end;i+=gridDim.y) {
        int idx=s->base.pair[Width==32 ? 2*i : i];
        routedProduct<T,4,T==Q5K,Width,true,true,128,Unroll,false,true,true,true>(
            g,w,x,y,blockIdx.x,up,nullptr,idx);
    }
}

template<int T>
void gate(int arm,const G *g,const Schedule *s,B w,B up,C x,F panel,F y) {
    if (!(arm&1)) return quad_routes::apply<T>(nullptr,g,s,w,up,x,panel,y);
    gateLoop<T,32,2,1><<<dim3(64,320),128>>>(g,s,w,up,panel,y);
    gateLoop<T,16,3,T==Q4K?2:1><<<dim3(64,144),128>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(nullptr,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128>>>(g,&s->base,w,up,panel,y);
}

template<int D,int Rows,int Width,int Blocks>
__global__ void __launch_bounds__(128,Blocks)
downLoop(const G *g,const Pairs *s,B w,C input,F out) {
    constexpr bool five=D==Q5K;
    int end = Width==16 ? s->pairs : s->singles;
    for (int i=blockIdx.y;i<end;i+=gridDim.y) {
        unsigned tile=Width==16 ? s->pair[i] : s->single[i];
        expertProduct<D,Rows,five,Width,true,1,false,false,five?2:3,512,five?2:5,true,true,128,G,true>(
            g,w,input,out,512,2048,five?352:420,true,tile);
    }
}

template<int D>
void down(int arm,const G *g,const Pairs *s,B w,C input,F out) {
    if (!(arm&2)) return compact_down::apply<D>(nullptr,g,s,w,input,out);
    constexpr bool five=D==Q5K;
    constexpr int singles=five ? 8 : 4;
    downLoop<D,4,16,3><<<dim3(128,720),128>>>(g,s,w,input,out);
    downLoop<D,singles,8,five?3:4><<<dim3(512/singles,144),128>>>(g,s,w,input,out);
    C tail=input+(G::longRows-LongDownRows)*512*4;
    matrixExpert<D,8,five,4,true,1,true,false,five?2:3,512,five?2:5,true>
        <<<dim3(64,256),128>>>(g,w,tail,out,512,2048,five?352:420,true);
}
}
