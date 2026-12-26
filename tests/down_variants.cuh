#pragma once
// Experimental down projection on the existing bank layout. Signed Q6_K
// integer products are in [-4064,4096], well inside the 2^23 binade when
// centered at 1.5 * 2^23. Do not reassociate the activation * d multiply.
template<int Type,int Count,int U,int Mode>
__device__ __forceinline__ void downTile(B w,C input,F routed,int slot,int mate,int row) {
    int lane=threadIdx.x&31;
    int ids[4]={slot,mate&255,(mate>>8)&255,(mate>>16)&255};
    float z[Count]={};
    C x[Count];
#pragma unroll
    for (int i=0;i<Count;i++)
        x[i]=input+(ids[i]/8)*9216+(ids[i]%8)*512;
#pragma unroll U
    for (int block=0;block<2;block++) {
        if constexpr (Type==Q5K) {
            PackedExpertTile<Q5K> tile(w+(2*row+block)*176,lane);
#pragma unroll
            for (int j=0;j<8;j++) {
                float weight=tile.template decode<Mode>(j);
#pragma unroll
                for(int i=0;i<Count;i++)
                    z[i]+=x[i][block*256+32*j+lane]*weight;
            }
        } else {
            B tile=w+(row/16)*(210*32);
            int b=(row%16)*2+block;
            unsigned q=((const unsigned *)tile)[b*32+lane];
            unsigned hi=((const unsigned short *)(tile+128*32))[b*32+lane];
            uint2 s=((const uint2 *)(tile+192*32))[b*2+lane/16];
            float d=__half2float(((const half *)(tile+208*32))[b]);
#pragma unroll
            for (int j=0;j<8;j++) {
                int lo=(q>>(16*(j/4)+8*(j%2)+4*((j/2)%2)))&15;
                unsigned sc=j<4?s.x:s.y;
                int scale=(signed char)(sc>>(8*(j%4)));
                if constexpr(Mode==1 || Mode==3)
                    scale=(signed char)__byte_perm(sc,0u,0x4440u+j%4);
                int code=lo+16*((hi>>(j*2))&3)-32;
                int prod=scale*code;
                float value=Mode>=2?__uint_as_float(0x4b400000u+unsigned(prod))-12582912.f:float(prod);
#pragma unroll
                for(int i=0;i<Count;i++)
                    z[i]+=x[i][block*256+32*j+lane]*d*value;
            }
        }
    }
#pragma unroll
    for(int i=0;i<Count;i++) {
        float value=warpSum(z[i]);
        if (!lane && (i!=3 || ids[3]!=ids[2])) routed[ids[i]*2048+row]=value;
    }
}
template<int Type,int Threads,int Blocks,int U,int Mode>
__global__ void __launch_bounds__(Threads,Blocks) testDown(
        Bank bank,B shared,C x,F routed,F dense,const int *ids,const int *peer,int routes) {
    int slot=blockIdx.y,row=blockIdx.x*(Threads/32)+threadIdx.x/32;
    if (slot>=routes) {
        int t=slot-routes;
        float v=packedDot<512,2048>(shared,x+t*9216+4096,row);
        if (!(threadIdx.x&31)) dense[t*2048+row]=v;
        return;
    }
    int mate=peer[slot];
    if(mate<0) return;
    B w=bank.base+bank.offset(2,bank.slots)+size_t(ids[slot])*bank.down;
    if(mate==slot) downTile<Type,1,U,Mode>(w,x,routed,slot,mate,row);
    else if(mate<256) downTile<Type,2,U,Mode>(w,x,routed,slot,mate,row);
    else downTile<Type,4,U,Mode>(w,x,routed,slot,mate,row);
}
