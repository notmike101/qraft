#pragma once
// Microbenchmark only. Leave the total bytes and order of the two planes unchanged.
template<bool Forward>
__global__ void convertGateRows(Bank bank,const int *slots) {
    int slot=slots[blockIdx.y];
    for(int i=0;i<blockIdx.y;i++) if(slots[i]==slot) return;
    int width=bank.gate/4096;
    Byte *row=bank.base+bank.offset(blockIdx.z,bank.slots)+slot*bank.gate+blockIdx.x*8*width;
    int k=threadIdx.x/32, lane=threadIdx.x%32;
    uint4 *ah=(uint4 *)(row+width*k), *bh=(uint4 *)row+k;
    Byte *al=row+width*k+16+lane, *bl=row+128+lane+32*k;
    unsigned *aq=(unsigned *)(row+width*k+width-128)+lane;
    unsigned *bq=(unsigned *)(row+8*(width-128))+32*k+lane;
    unsigned q=*(Forward?aq:bq), hi=width==176?*(Forward?al:bl):0;
    uint4 h=*(Forward?ah:bh);
    __syncthreads();
    *(Forward?bq:aq)=q;
    if(width==176) *(Forward?bl:al)=Byte(hi);
    if(!lane) *(Forward?bh:ah)=h;
}

template<int Type,int U,int Mode,int Count>
__device__ __forceinline__ void planarDots(B plane,size_t stride,C input,F out,int row,int slot,int mate) {
    constexpr int W=Type==Q4K?144:176;
    int lane=threadIdx.x%32;
    int ids[4]={slot,mate&255,(mate>>8)&255,(mate>>16)&255};
    float g[Count]={},u[Count]={};
    B gate=plane+row*8*W,up=gate+stride;
#pragma unroll U
    for(int k=0;k<8;k++) {
        auto tile=[&](B p) {
            unsigned q=((const unsigned *)(p+8*(W-128)))[32*k+lane];
            unsigned hi=Type==Q5K?p[128+32*k+lane]:0;
            return PackedExpertTile<Type>(((const uint4 *)p)[k],q,hi);
        };
        auto a=tile(gate),b=tile(up);
#pragma unroll
        for(int j=0;j<8;j++) {
            float x=a.template decode<Mode>(j),y=b.template decode<Mode>(j);
#pragma unroll
            for(int i=0;i<Count;i++) {
                float v=input[(ids[i]/8)*2048+k*256+j*32+lane];
                g[i]+=v*x;
                u[i]+=v*y;
            }
        }
    }
#pragma unroll
    for(int i=0;i<Count;i++) {
        float a=warpSum(g[i]),b=warpSum(u[i]);
        if(!lane && (i!=3 || ids[3]!=ids[2]))
            out[(ids[i]/8)*9216+(ids[i]%8)*512+row]=silu(a)*b;
    }
}

template<int Type,int Blocks,int U,int Mode,int Group>
__global__ void __launch_bounds__(128,Blocks) planarGate(Bank bank,B g,B u,C x,F out,
                                                          const int *ids,const int *peer,int routes) {
    int slot=sharedSlot<Group,Group==1?0:2>(routes),row=blockIdx.x*4+threadIdx.x/32;
    if(slot>=routes) {
        if constexpr(Group==2) {
            int first=(slot-routes)*2,tokens=routes/8;
            float a[2]={},b[2]={};
            sharedBatchDot<2048,512,2048,2,8>(g,x,row,first,tokens,a);
            sharedBatchDot<2048,512,2048,2,8>(u,x,row,first,tokens,b);
#pragma unroll
            for(int i=0;i<2;i++) if(!(threadIdx.x&31) && first+i<tokens)
                out[(first+i)*9216+4096+row]=silu(a[i])*b[i];
        } else {
            int t=slot-routes;
            float a=packedDot<2048,512>(g,x+t*2048,row),b=packedDot<2048,512>(u,x+t*2048,row);
            if(!(threadIdx.x&31)) out[t*9216+4096+row]=silu(a)*b;
        }
        return;
    }
    int mate=peer[slot];
    if(mate<0) return;
    B w=bank.base+size_t(ids[slot])*bank.gate;
    size_t stride=bank.offset(1,bank.slots);
    if(mate==slot) planarDots<Type,U,Mode,1>(w,stride,x,out,row,slot,mate);
    else if(mate<256) planarDots<Type,U,Mode,2>(w,stride,x,out,row,slot,mate);
    else planarDots<Type,U,Mode,4>(w,stride,x,out,row,slot,mate);
}
