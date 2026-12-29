#pragma once

// Test only. Preserve the actual group ordering and all eight assignments per token.
// Materialize only the information read by Width=16, keeping compact GGUF weights.
namespace down_address {
using G = eight_window::G;
using Pairs = eight_window::Pairs;
constexpr int limit = Pairs::maxPair;
static_assert(limit==1072 && G::longRows/2 < 4096 && G::capacity==2048);

template<class Record>
__global__ void prepare(const G *g, const Pairs *s, Record *records) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=s->pairs) return;
    unsigned id = s->pair[i];
    Tile t = g->list[id];
    int n = min(16,g->count[t.expert]-t.offset);
    // Pair offsets are multiples of 16 in [0,2032]. There are 13..16 real routes.
    if constexpr (sizeof(Record)==4)
        records[i] = id | (unsigned(t.expert)<<12) | (unsigned(t.offset/16)<<20) | (unsigned(n)<<27);
    else
        records[i] = make_int4(id,t.expert,t.offset,n);
}

// Adapt the decoded fields to expertProduct without duplicating any arithmetic.
// Its count lookup only needs the endpoint of this pair. Its row lookup must
// still use the real scatter destinations, including non-contiguous ranks.
struct View {
    static constexpr int last = G::last, shortCount = 0;
    static constexpr int used = G::longRows/2;
    struct Current {
        Tile tile;
        __device__ Tile operator[](unsigned) const { return tile; }
    } list;
    struct End {
        int value;
        __device__ int operator[](int) const { return value; }
    } count;
    const int (*rows)[G::capacity];
};

template<int D, class Record>
__global__ void __launch_bounds__(128,3)
mainGrid(const G *g, const Pairs *s, const Record *records, B w, C input, F out) {
    int i = blockIdx.y;
    if (i>=s->pairs) return;
    unsigned id;
    Tile t;
    if constexpr (sizeof(Record)==4) {
        unsigned x = records[i];
        id = x & 4095;
        t = {int((x>>12)&255),int((x>>20)&127)*16,int(x>>27)};
    } else {
        int4 x = records[i];
        id = x.x;
        t = {x.y,x.z,x.w};
    }
    View v{{t},{t.offset+t.size},g->rows};
    constexpr bool five = D==Q5K;
    expertProduct<D,4,five,16,true,1,false,false,five?2:3,512,five?2:5,true,true,128,View,true>(
        &v,w,input,out,512,2048,five?352:420,true,id);
}

template<int D, class Record>
void apply(const G *g, const Pairs *s, Record *records, B w, C input, F out) {
    prepare<<<(limit+127)/128,128>>>(g,s,records);
    mainGrid<D><<<dim3(128,limit),128>>>(g,s,records,w,input,out);
    constexpr bool five = D==Q5K;
    constexpr int rows = five ? 8 : 4;
    eight_window::project<D,rows,8,five?3:4><<<dim3(512/rows,256),128>>>(g,s,w,input,out);
    C tail = input + (G::longRows-LongDownRows)*512*4;
    matrixExpert<D,8,five,4,true,1,true,false,five?2:3,512,five?2:5,true>
        <<<dim3(64,256),128>>>(g,w,tail,out,512,2048,five?352:420,true);
}
}
