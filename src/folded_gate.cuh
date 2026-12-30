#pragma once

// Reorder the four float4 groups of one complete 16-route pair
// by feature lane, so the first one or two XOR partners line up directly.
namespace folded_gate {
using G = eight_window::G;
using Schedule = eight_window::Schedule;

template<int Bits>
__global__ void stage(const G *g, C x, float4 *panel) {
    static_assert(Bits==1 || Bits==2);
    int group = blockIdx.y, index = group/2;
    if (index>=g->used) return;
    Tile tile = g->list[index];
    int col = blockIdx.x*256 + threadIdx.x;
    float v[4];
#pragma unroll
    for (int j=0; j<4; ++j) {
        int pos = 4*(group%2)+j;
        int row = pos<tile.size ? g->rows[tile.expert][tile.offset+pos]/8 : 0;
        v[j] = x[row*2048+col];
    }
    // A partial second tile may have just five valid rows. Test the count
    // from the beginning of the pair. Leave any remaining single unchanged.
    int relative = 2*((tile.offset/8)%2)+group%2;
    if (g->count[tile.expert]-(tile.offset&~15)>=13)
        group = group-relative+(relative^((col>>3)&(Bits==1 ? 2 : 3)));
    panel[group*2048+col] = make_float4(v[0],v[1],v[2],v[3]);
}

template<int T, int Width, int Bits>
__global__ void __launch_bounds__(128,Width==32 ? 2 : 3)
project(const G *g, const Schedule *s, B gate, B up, C panel, F y) {
    int i = quad_routes::index<Width>(s);
    constexpr int unroll = Width==16 && T==Q4K ? 2 : 1;
    if (i>=0)
        routedProduct<T,4,T==Q5K,Width,true,true,128,unroll,false,true,true,true,G,C,false,Bits>(
            g,gate,panel,y,blockIdx.x,up,nullptr,i);
}

template<int T, int Bits>
void apply(const G *g, const Schedule *s, B w, B up, C x, F panel, F y, cudaStream_t stream=nullptr) {
    stage<Bits><<<dim3(8,G::longRows),256,0,stream>>>(g,x,reinterpret_cast<float4 *>(panel));
    project<T,32,Bits><<<dim3(64,eight_window::Pairs::maxPair/2),128,0,stream>>>(g,s,w,up,panel,y);
    project<T,16,Bits><<<dim3(64,256),128,0,stream>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128,0,stream>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(stream,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128,0,stream>>>(g,&s->base,w,up,panel,y);
}
}
