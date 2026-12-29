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

template<class List, class Index>
__device__ __forceinline__ void buildGroups(const List *g, Index *s) {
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

__global__ void group(const G *g, Schedule *s) {
    buildGroups(g,s);
}

template<int Width, class Index>
__device__ __forceinline__ int index(const Index *s) {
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

template<int T, int Width, int Blocks, int Unroll>
__global__ void __launch_bounds__(128,Blocks)
storeGrid(const G *g, const Schedule *s, B gate, B up, C x, F y) {
    int i = index<Width>(s);
    if (i<0) return;
    routedProduct<T,4,T==Q5K,Width,true,true,128,Unroll,false,true,true,true,G,C,true>(
        g,gate,x,y,blockIdx.x,up,nullptr,i);
}

template<int T, int Rows=4, bool FoldStore=false>
void apply(cudaStream_t stream, const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    static_assert(Rows==4 || Rows==2);
    if constexpr (FoldStore) {
        static_assert(Rows==4);
        storeGrid<T,32,2,1><<<dim3(64,maxQuad),128,0,stream>>>(g,s,w,up,panel,y);
        storeGrid<T,16,3,T==Q4K?2:1><<<dim3(64,256),128,0,stream>>>(g,s,w,up,panel,y);
    } else {
        if constexpr (Rows==4)
            gateGrid<T,4,32,2,1><<<dim3(64,maxQuad),128,0,stream>>>(g,s,w,up,panel,y);
        else
            gateGrid<T,2,32,3,1><<<dim3(128,maxQuad),128,0,stream>>>(g,s,w,up,panel,y);
        gateGrid<T,4,16,3,T==Q4K?2:1><<<dim3(64,256),128,0,stream>>>(g,s,w,up,panel,y);
    }
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128,0,stream>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(stream,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128,0,stream>>>(g,&s->base,w,up,panel,y);
}
}
