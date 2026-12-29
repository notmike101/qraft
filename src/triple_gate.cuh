#pragma once

// Down still visits the original 16 + 8 route slots. The
// combined assignments occupy the ends of both lists in the same order.
namespace triple_gate {
using G = quad_routes::G;
struct Schedule {
    quad_routes::Schedule down;
    int triples;
};
static_assert((sizeof(Schedule)+255)/256 == (sizeof(quad_routes::Schedule)+255)/256);

__global__ void group(const G *g, Schedule *s) {
    __shared__ int pair[256], triple[256];
    auto &base = s->down.base;
    int lane = threadIdx.x, quads = 0, pairs = 0, singles = 0, triples = 0;
    unsigned lower = (1u<<lane)-1;
    for (int i=lane; i-lane<g->used; i+=32) {
        bool q=false, t=false, p=false, u=false;
        if (i<g->used) {
            Tile a = g->list[i];
            int n = g->count[a.expert]-a.offset;
            if (a.offset%32==0) {
                q = n>=29;
                t = n>=21 && n<29;
                p = n>=13 && n<21;
                u = n<13;
            }
        }
        unsigned qm = __ballot_sync(0xffffffff,q);
        unsigned tm = __ballot_sync(0xffffffff,t);
        unsigned pm = __ballot_sync(0xffffffff,p);
        unsigned um = __ballot_sync(0xffffffff,u);
        if (q) {
            int j = 2*(quads+__popc(qm & lower));
            base.pair[j] = i;
            base.pair[j+1] = i+2;
        }
        if (t) triple[triples+__popc(tm & lower)] = i;
        if (p) pair[pairs+__popc(pm & lower)] = i;
        if (u) base.single[singles+__popc(um & lower)] = i;
        quads += __popc(qm);
        triples += __popc(tm);
        pairs += __popc(pm);
        singles += __popc(um);
    }
    __syncwarp();
    for (int j=lane;j<pairs;j+=32)
        base.pair[2*quads+j] = pair[j];
    for (int j=lane;j<triples;j+=32) {
        base.pair[2*quads+pairs+j] = triple[j];
        base.single[singles+j] = triple[j]+2;
    }
    if (!lane) {
        s->triples = triples;
        s->down.quads = quads;
        base.pairs = 2*quads+pairs+triples;
        base.singles = singles+triples;
    }
}

template<int T, int Rows, int Width, int Blocks, int Unroll>
__global__ void __launch_bounds__(128,Blocks)
residual(const G *g, const Schedule *s, B gate, B up, C x, F y) {
    const auto &base = s->down.base;
    int i = blockIdx.y;
    if constexpr (Width==24) {
        if (i>=s->triples) return;
        i = base.pair[base.pairs-s->triples+i];
    } else if constexpr (Width==16) {
        i += 2*s->down.quads;
        if (i>=base.pairs-s->triples) return;
        i = base.pair[i];
    } else {
        static_assert(Width==8);
        if (i>=base.singles-s->triples) return;
        i = base.single[i];
    }
    routedProduct<T,Rows,T==Q5K,Width,true,true,128,Unroll,false,true,true,true>(
        g,gate,x,y,blockIdx.x,up,nullptr,i);
}

template<int T,int Blocks>
void apply(cudaStream_t stream, const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    quad_routes::gateGrid<T,4,32,2,1><<<dim3(64,quad_routes::maxQuad),128,0,stream>>>(g,&s->down,w,up,panel,y);
    residual<T,4,24,Blocks,1><<<dim3(64,256),128,0,stream>>>(g,s,w,up,panel,y);
    residual<T,4,16,3,T==Q4K?2:1><<<dim3(64,256),128,0,stream>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    residual<T,rows,8,T==Q4K?2:4,1><<<dim3(256/rows,256),128,0,stream>>>(g,s,w,up,panel,y);
    stageGateRows<false,true>(stream,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128,0,stream>>>(g,&s->down.base,w,up,panel,y);
}
}
