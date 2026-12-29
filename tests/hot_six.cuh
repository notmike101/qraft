#pragma once

// The gate has finished using the original pair list. Partition a copy and
// retain the original list, including the unpaired and four-route tails.
namespace prepared_six {
struct Selection {
    Pairs hot, cold;
    int expert[15];
};

__global__ void selectRows(const G *g, const Pairs *s, Selection *pick, int limit) {
    __shared__ int key[256], slot[256];
    int e = threadIdx.x;
    int pairs = (g->count[e]+3)/16;
    int score = 256*pairs+255-e;
    key[e] = score;
    __syncthreads();
    int rank = 0;
#pragma unroll 8
    for (int i=0;i<256;i++) rank += key[i]>score;
    slot[e] = rank<limit ? rank : -1;
    if (rank<limit) pick->expert[rank] = pairs ? e : -1;
    __syncthreads();

    // One warp stably splits the schedule. Store the selected plane in
    // the high half of the hot tile index, keeping its original low bits.
    if (e>=32) return;
    int hot=0, cold=0;
    unsigned lower = (1u<<e)-1;
    for (int base=0;base<s->pairs;base+=32) {
        bool live = base+e<s->pairs;
        int tile = live ? s->pair[base+e] : 0;
        int plane = live ? slot[g->list[tile].expert] : -1;
        unsigned h = __ballot_sync(0xffffffff,live && plane>=0);
        unsigned c = __ballot_sync(0xffffffff,live && plane<0);
        if (live && plane>=0) pick->hot.pair[hot+__popc(h&lower)] = tile | (plane<<16);
        if (live && plane<0) pick->cold.pair[cold+__popc(c&lower)] = tile;
        hot += __popc(h);
        cold += __popc(c);
    }
    if (!e) {
        pick->hot.pairs = hot;
        pick->cold.pairs = cold;
    }
}

__global__ void expandRows(const Selection *pick, B w, uint4 *data) {
    int plane = blockIdx.y;
    int expert = pick->expert[plane];
    if (expert<0) return;
    int index = blockIdx.x*256+threadIdx.x;
    int block = index/32, lane = index%32, i = block%32;
    B src = w+(expert*128+block/32)*6720;
    unsigned q = reinterpret_cast<const unsigned *>(src)[i*32+lane];
    unsigned hi = reinterpret_cast<const unsigned short *>(src+4096)[i*32+lane];
    uint2 s = reinterpret_cast<const uint2 *>(src+6144)[2*i+lane/16];
    unsigned pair[4] = {};
#pragma unroll
    for (int j=0;j<8;j++) {
        int value = int(sixValue<2>(q,hi,s,j));
        pair[j/2] |= unsigned(value+32768) << (16*(j%2));
    }
    data[plane*131072+index] = make_uint4(pair[0],pair[1],pair[2],pair[3]);
}

inline void verify(const G *g, const Pairs *s, const Selection *pick, int limit) {
    int counts[256];
    Pairs src;
    Selection result;
    CHECK(cudaMemcpy(counts,g->count,sizeof(counts),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&src,s,sizeof(src),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&result,pick,sizeof(result),cudaMemcpyDeviceToHost));
    vector<Tile> list(G::last+1);
    CHECK(cudaMemcpy(list.data(),g->list,list.size()*sizeof(Tile),cudaMemcpyDeviceToHost));
    vector<int> order;
    for (int i=0;i<256;i++) order.push_back(i);
    auto pairs = [&](int i) { return (counts[i]+3)/16; };
    std::stable_sort(order.begin(),order.end(),[&](int i,int j) { return pairs(i)>pairs(j); });
    int slot[256];
    std::fill(slot,slot+256,-1);
    for (int i=0;i<limit;i++) {
        int e = order[i];
        require(result.expert[i]==(pairs(e) ? e : -1),"Q6 expert rank");
        slot[e] = i;
    }
    int hot=0, cold=0;
    for (int j=0;j<src.pairs;j++) {
        int i = src.pair[j];
        require(i>=0 && i<=G::last,"Q6 input index");
        int h = slot[list[i].expert];
        if (h>=0) require(result.hot.pair[hot++]==(i | (h<<16)),"Q6 hot index");
        else require(result.cold.pair[cold++]==i,"Q6 cold index");
    }
    require(hot==result.hot.pairs && cold==result.cold.pairs && hot<=limit*128,"Q6 pair counts");
}

inline void cached(int limit, const G *g, const Pairs *s, B w, C x, F y, Selection *pick, uint4 *data,
                   bool check) {
    selectRows<<<1,256>>>(g,s,pick,limit);
    if (check) verify(g,s,pick,limit);
    expandRows<<<dim3(512,limit),256>>>(pick,w,data);
    int groups = std::min(limit*128,int(Pairs::maxPair));
    project16<true><<<dim3(128,groups),128>>>(g,&pick->hot,w,data,x,y);
    project<Q6K,4,16,3><<<dim3(128,Pairs::maxPair),128>>>(g,&pick->cold,w,x,y);
    project<Q6K,4,8,4><<<dim3(128,256),128>>>(g,s,w,x,y);
    C tail = x + (G::longRows-LongDownRows)*512*4;
    matrixExpert<Q6K,8,false,4,true,1,true,false,3,512,5,true>
        <<<dim3(64,256),128>>>(g,w,tail,y,512,2048,420,true);
}
}
