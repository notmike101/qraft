#pragma once
// Reuse only the unused end of the eight-chunk attention loan. Keep the
// compact source for all experts, the residual grids and the next window.
namespace expanded_gate {
using namespace eight_window;
constexpr int slots = 3;
constexpr int plane = 256*2048;  // float4 per pair of output channels
struct Selection {
    int hot, cold;
    int expert[slots], hit[slots*64], miss[Pairs::maxPair/2];
};
struct Runs {
    Selection pick;
    alignas(16) float4 decoded[slots*plane];
};

// Rank by current full-grid work, breaking ties by expert id. Only the
// gate32 list changes. The down projection keeps the original pair indices.
__global__ void select(const G *g, const Schedule *s, Selection *out) {
    __shared__ int scores[256], slot[256];
    int e = threadIdx.x;
    int count = (g->count[e]+3)/32;
    int score = 256*count+255-e;
    scores[e] = score;
    __syncthreads();
    int rank = 0;
#pragma unroll 8
    for (int i=0; i<256; ++i) rank += scores[i]>score;
    slot[e] = rank<slots ? rank : -1;
    if (rank<slots) out->expert[rank] = count ? e : -1;
    __syncthreads();
    if (e>=32) return;
    int hot = 0, cold = 0;
    unsigned lower = (1u<<e)-1;
    for (int i=e; i-e<s->quads; i+=32) {
        bool active = i<s->quads;
        int tile = active ? s->base.pair[2*i] : 0;
        int cached = active ? slot[g->list[tile].expert] : -1;
        unsigned h = __ballot_sync(0xffffffff,active && cached>=0);
        unsigned c = __ballot_sync(0xffffffff,active && cached<0);
        if (active && cached>=0) out->hit[hot+__popc(h&lower)] = tile | (cached<<16);
        if (active && cached<0) out->miss[cold+__popc(c&lower)] = tile;
        hot += __popc(h);
        cold += __popc(c);
    }
    if (!e) {
        out->hot = hot;
        out->cold = cold;
    }
}

template<int T>
__global__ void expand(Runs *runs, B gate, B up) {
    int slot = blockIdx.y, e = runs->pick.expert[slot];
    if (e<0) return;
    int i = blockIdx.x*128+threadIdx.x;
    int pair = i/256, k = (i/32)%8, lane = i%32;
    int row = 512*e+2*pair;
    linked_gate::Block<T> a,b,c,d;
    a.load(gate,row,k,lane);
    b.load(gate,row+1,k,lane);
    c.load(up,row,k,lane);
    d.load(up,row+1,k,lane);
#pragma unroll
    for (int j=0; j<8; ++j)
        runs->decoded[slot*plane+pair*2048+k*256+j*32+lane] =
            make_float4(a.value(j),b.value(j),c.value(j),d.value(j));
}

__global__ void __launch_bounds__(128,2)
hotGrid(const Runs *runs, const float4 *x, F y) {
    if (blockIdx.y>=runs->pick.hot) return;
    int tag = runs->pick.hit[blockIdx.y], tile = tag&65535;
    int pair = (blockIdx.z*gridDim.x+blockIdx.x)*4+threadIdx.x/32;
    int lane = threadIdx.x%32;
    const float4 *w = runs->decoded+(tag>>16)*plane+pair*2048;
    float sums[32][4] = {};
#pragma unroll 4
    for (int j=0; j<64; ++j) {
        float4 weight = w[j*32+lane];
#pragma unroll
        for (int i=0; i<8; ++i) {
            float4 v = x[(2*tile+i)*2048+j*32+lane];
#pragma unroll
            for (int t=0; t<4; ++t) {
                float a = t==0 ? v.x : t==1 ? v.y : t==2 ? v.z : v.w;
                sums[4*i+t][0] += a*weight.x;
                sums[4*i+t][1] += a*weight.y;
                sums[4*i+t][2] += a*weight.z;
                sums[4*i+t][3] += a*weight.w;
            }
        }
    }
#pragma unroll
    for (int halfTile=0; halfTile<2; ++halfTile) {
        float gates[32], values[32];
#pragma unroll
        for (int j=0; j<32; ++j) {
            int i = 16*halfTile+(j/8)*4+j%4, col = j/4%2;
            gates[j] = sums[i][col];
            values[j] = sums[i][2+col];
        }
        float gate = reduceScatter<16>(gates,lane);
        float value = reduceScatter<16>(values,lane);
        int group = 2*tile+4*halfTile+lane/8, col = 2*pair+lane/4%2;
        y[(group*512+col)*4+lane%4] = silu(gate)*value;
    }
}

template<int T>
__global__ void __launch_bounds__(128,2)
missGrid(const G *g, const Runs *runs, B gate, B up, C x, F y) {
    if (blockIdx.y>=runs->pick.cold) return;
    routedProduct<T,4,T==Q5K,32,true,true,128,1,false,true,true,true>(
        g,gate,x,y,blockIdx.x,up,nullptr,runs->pick.miss[blockIdx.y]);
}

template<int T>
void mainGrid(int mode, const G *g, const Schedule *s, Runs *runs, B w, B up, F panel, F y) {
    select<<<1,256>>>(g,s,&runs->pick);
    expand<T><<<dim3(512,slots),128>>>(runs,w,up);
    int band = mode==1 ? 64 : 4;
    hotGrid<<<dim3(band,slots*64,64/band),128>>>(runs,reinterpret_cast<const float4 *>(panel),y);
    missGrid<T><<<dim3(64,Pairs::maxPair/2),128>>>(g,runs,w,up,panel,y);
}

inline void verify(const G *g, const Schedule *s, const Runs *runs) {
    Selection p;
    Schedule h;
    int counts[256], rank[256], place[256];
    Tile list[G::capacity+96];
    CHECK(cudaMemcpy(&p,&runs->pick,sizeof(p),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&h,s,sizeof(h),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(counts,g->count,sizeof(counts),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(list,g->list,sizeof(list),cudaMemcpyDeviceToHost));
    for (int e=0; e<256; ++e) {
        rank[e] = e;
        place[e] = -1;
    }
    auto work = [&](int e) { return (counts[e]+3)/32; };
    std::stable_sort(rank,rank+256,[&](int a,int b) { return work(a)>work(b); });
    for (int j=0; j<slots; ++j) {
        require(p.expert[j]==(work(rank[j]) ? rank[j] : -1),"wrong gate cache selection");
        place[rank[j]] = j;
    }
    require(p.hot>=0 && p.hot<=slots*64 && p.cold>=0 && p.cold<=Pairs::maxPair/2 &&
                p.hot+p.cold==h.quads && h.quads<=Pairs::maxPair/2,"gate cache list size");
    int hot = 0, cold = 0;
    for (int i=0; i<h.quads; ++i) {
        int tile = h.base.pair[2*i];
        require(tile>=0 && tile+3<G::capacity+96 && unsigned(list[tile].expert)<256,"gate tile");
        int slot = place[list[tile].expert];
        if (slot>=0) {
            require(hot<p.hot && p.hit[hot]==(tile|(slot<<16)),"gate hit order");
            ++hot;
        } else {
            require(cold<p.cold && p.miss[cold]==tile,"gate miss order");
            ++cold;
        }
    }
    require(hot==p.hot && cold==p.cold,"unconsumed gate index");
}
}
