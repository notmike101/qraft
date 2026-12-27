#pragma once
// Keep the route list and the two downstream grids intact. These lists
// point at the start of each width-16 or width-8 projection in that list.
namespace fusion_window {
using G = FourGroups;
using Six = RouteGroups<1536>;
template<class List> struct PanelSchedule {
    static constexpr int maxPair = List::longRows/4, maxSingle = 256;
    int pairs, singles;
    int pair[maxPair], single[maxSingle];
};
using Index = PanelSchedule<G>;

// One warp preserves adjacency (and hence weight locality) across the
// entire schedule. At most one unpaired regular tile per expert.
template<class List> __global__ void compact(const List *g, PanelSchedule<List> *out) {
    int lane = threadIdx.x, pairs = 0, singles = 0;
    unsigned lower = (1u<<lane)-1;
    for (int i=0; i<g->used; i+=32) {
        int idx = i+lane;
        bool start = false, paired = false;
        if (idx < g->used) {
            Tile t = g->list[idx];
            start = t.offset%16==0;
            paired = g->count[t.expert]-t.offset >= 13;
        }
        unsigned p = __ballot_sync(0xffffffff,start && paired);
        unsigned s = __ballot_sync(0xffffffff,start && !paired);
        if (start && paired) out->pair[pairs+__popc(p & lower)] = idx;
        if (start && !paired) out->single[singles+__popc(s & lower)] = idx;
        pairs += __popc(p);
        singles += __popc(s);
    }
    if (!lane) {
        out->pairs = pairs;
        out->singles = singles;
    }
}

template<int T, int Rows, int Width, int Blocks, bool Bias, int Unroll, bool Fuse, bool Sort, class List>
__global__ void __launch_bounds__(128,Blocks)
panelProjection(const List *g, const PanelSchedule<List> *schedule, B gate, B up, C panel, F y) {
    int idx = blockIdx.y;
    if constexpr (Sort) {
        static_assert(Width != 4);
        if (idx >= (Width==16 ? schedule->pairs : schedule->singles))
            return;
        idx = Width==16 ? schedule->pair[idx] : schedule->single[idx];
    }
    routedProduct<T,Rows,Bias,Width,true,Width!=4,128,Unroll,false,Fuse,Fuse,Sort>(
        g,gate,panel,y,blockIdx.x,up,nullptr,idx);
}

template<int T, bool Fuse, bool Sort, class List>
void regular(cudaStream_t s, const List *g, const PanelSchedule<List> *idx, B gate, B up, C panel, F y) {
    constexpr int wide = Sort ? PanelSchedule<List>::maxPair : List::longRows/2;
    constexpr int single = Sort ? PanelSchedule<List>::maxSingle : List::longRows/2;
    constexpr int rows = T==Q4K ? 8 : 4, extent = Fuse ? 256 : 128;
    panelProjection<T,4,16,3,T==Q5K,T==Q4K ? 2 : 1,Fuse,Sort>
        <<<dim3(extent/4,wide),128,0,s>>>(g,idx,gate,up,panel,y);
    panelProjection<T,rows,8,T==Q4K ? 2 : 4,false,1,Fuse,Sort>
        <<<dim3(extent/rows,single),128,0,s>>>(g,idx,gate,up,panel,y);
}

// Only the regular tiles have been staged on entry. Reuse the range
// [22, 30) MiB of the 102 MiB panel once all regular reads have finished.
template<int T>
void delayed(cudaStream_t s, const Six *g, const PanelSchedule<Six> *idx, B gate, B up, C x, F panel, F y) {
    static_assert(LongDownRows+256 <= Six::longRows);
    regular<T,true,true>(s,g,idx,gate,up,panel,y);
    stageGateRows<false,true>(s,g,x,panel);
    panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128,0,s>>>(g,idx,gate,up,panel,y);
}

template<int T, bool Fuse, bool Sort>
void project(cudaStream_t s, const G *g, const Index *idx, B gate, B up, C x, C panel, F y) {
    regular<T,Fuse,Sort>(s,g,idx,gate,up,panel,y);
    [[maybe_unused]] C tail = panel+(G::longRows-LongDownRows)*2048*4;
    if constexpr (Fuse)
        panelProjection<T,8,4,4,false,1,true,false>
            <<<dim3(32,256),128,0,s>>>(g,idx,gate,up,tail,y);
    else if constexpr (T==Q4K)
        matrixExpert<T,8,true,4,true,1,true,false,1,2048,2>
            <<<dim3(16,256),128,0,s>>>(g,gate,x,y,2048,512,1152,false);
    else
        routedTile<T,8,4,false,4,true><<<dim3(16,256),128,0,s>>>(g,gate,tail,y);
}
}
