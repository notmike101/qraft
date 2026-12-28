#pragma once

// Four adjacent regular tiles hold 29-32 assignments of one expert. Preserve
// their two original pair indices so either projection can still use v82.
namespace quad_routes {
using G = fusion_window::Six;
using Pairs = fusion_window::PanelSchedule<G>;
struct Schedule {
    Pairs base;
    int quads;
};
static_assert((sizeof(Schedule)+255)/256 == (sizeof(Pairs)+255)/256);
constexpr int maxQuad = Pairs::maxPair/2;
constexpr int arms = 6;

__global__ void group(const G *g, Schedule *s) {
    // Each expert has at most one residual pair and one residual single.
    __shared__ int residual[256];
    int lane = threadIdx.x, quads = 0, pairs = 0, singles = 0;
    unsigned lower = (1u<<lane)-1;
    for (int i=lane; i-lane<g->used; i+=32) {
        bool q = false, p = false, u = false;
        if (i<g->used) {
            Tile t = g->list[i];
            int left = g->count[t.expert]-t.offset;
            q = t.offset%32==0 && left>=29;
            p = t.offset%32==0 && left>=13 && left<29;
            u = t.offset%16==0 && left<13;
        }
        unsigned qm = __ballot_sync(0xffffffff,q);
        unsigned pm = __ballot_sync(0xffffffff,p);
        unsigned um = __ballot_sync(0xffffffff,u);
        if (q) {
            int pos = 2*(quads+__popc(qm & lower));
            s->base.pair[pos] = i;
            s->base.pair[pos+1] = i+2;
        }
        if (p) residual[pairs+__popc(pm & lower)] = i;
        if (u) s->base.single[singles+__popc(um & lower)] = i;
        quads += __popc(qm);
        pairs += __popc(pm);
        singles += __popc(um);
    }
    __syncwarp();
    for (int j=lane; j<pairs; j+=32)
        s->base.pair[2*quads+j] = residual[j];
    if (!lane) {
        s->quads = quads;
        s->base.pairs = 2*quads+pairs;
        s->base.singles = singles;
    }
}

template<int Width>
__device__ __forceinline__ int index(const Schedule *s) {
    int i = blockIdx.y;
    if constexpr (Width==32)
        return i<s->quads ? s->base.pair[2*i] : -1;
    i += 2*s->quads;
    return i<s->base.pairs ? s->base.pair[i] : -1;
}

template<int T, int Rows, int Width, int Blocks, int Unroll>
__global__ void __launch_bounds__(128,Blocks)
gateGrid(const G *g, const Schedule *s, B gate, B up, C x, F y) {
    int i = index<Width>(s);
    if (i<0) return;
    routedProduct<T,Rows,T==Q5K,Width,true,true,128,Unroll,false,true,true,true>(
        g,gate,x,y,blockIdx.x,up,nullptr,i);
}

template<int T>
void gate(int arm, const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    if (arm!=2 && arm!=3)
        return fusion_window::delayed<T>(nullptr,g,&s->base,w,up,x,panel,y);
    if (arm==2)
        gateGrid<T,4,32,2,1><<<dim3(64,maxQuad),128>>>(g,s,w,up,panel,y);
    else
        gateGrid<T,2,32,3,1><<<dim3(128,maxQuad),128>>>(g,s,w,up,panel,y);
    gateGrid<T,4,16,3,T==Q4K?2:1><<<dim3(64,256),128>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(nullptr,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128>>>(g,&s->base,w,up,panel,y);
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
