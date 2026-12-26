#pragma once
#include "signed_six.cuh"
#include "warp_finish.cuh"
// Multi-row down projection on the existing bank layout. Signed Q6_K
// integer products are in [-4064,4096], well inside the 2^23 binade when
// centered at 1.5 * 2^23. Do not reassociate the activation * d multiply.
template<int Type,int Count,int U,int Mode,int Rows,int Finish=0,bool Vector=false>
__device__ __forceinline__ void downRows(B w,C input,F routed,int slot,int mate,int row) {
    static_assert(Type == Q5K || Type == Q6K);
    int lane=threadIdx.x&31;
    int ids[4]={slot,mate&255,(mate>>8)&255,(mate>>16)&255};
    float z[Rows][Count]={};
    C x[Count];
#pragma unroll
    for (int i=0;i<Count;i++)
        x[i]=input+(ids[i]/8)*9216+(ids[i]%8)*512;
#pragma unroll U
    for (int block=0;block<2;block++) {
        float act[Count][8];
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            if constexpr (Vector) {
#pragma unroll
                for (int j = 0; j < 8; j += 4) {
                    C src = x[i] + block * 256 + j * 32 + lane * 4;
                    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(act[i][j]), "=f"(act[i][j + 1]), "=f"(act[i][j + 2]),
                                   "=f"(act[i][j + 3]) : "l"(src) : "memory");
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    act[i][j] = x[i][block * 256 + 32 * j + lane];
            }
        }
#pragma unroll
        for(int r=0;r<Rows;r++) {
            if constexpr (Type==Q5K) {
                PackedExpertTile<Q5K> tile(w+(2*(row+r)+block)*176,lane);
#pragma unroll
                for (int j=0;j<8;j++) {
                    float weight=tile.template decode<Mode>(j);
#pragma unroll
                    for(int i=0;i<Count;i++)
                        z[r][i]+=act[i][j]*weight;
                }
            } else {
                B tile=w+((row+r)/16)*(210*32);
                int b=((row+r)%16)*2+block;
                unsigned q=((const unsigned *)tile)[b*32+lane];
                unsigned hi=((const unsigned short *)(tile+128*32))[b*32+lane];
                uint2 s=((const uint2 *)(tile+192*32))[b*2+lane/16];
                float d=__half2float(((const half *)(tile+208*32))[b]);
#pragma unroll
                for (int j=0;j<8;j++) {
                    float value;
                    if constexpr(Mode>=12)
                        value=sixValue<Mode-12>(q,hi,s,j);
                    else {
                        int lo=(q>>(16*(j/4)+8*(j%2)+4*((j/2)%2)))&15;
                        unsigned sc=j<4?s.x:s.y;
                        int scale=(signed char)(sc>>(8*(j%4)));
                        if constexpr(Mode==1 || Mode==3)
                            scale=(signed char)__byte_perm(sc,0u,0x4440u+j%4);
                        int code=lo+16*((hi>>(j*2))&3)-32;
                        int prod=scale*code;
                        value=Mode>=2?__uint_as_float(0x4b400000u+unsigned(prod))-12582912.f:float(prod);
                    }
#pragma unroll
                    for(int i=0;i<Count;i++)
                        z[r][i]+=act[i][j]*d*value;
                }
            }
        }
    }
    if constexpr(Finish==2 || (Finish==3 && Count>1)) {
        constexpr int N=Rows*(Count == 3 ? 4 : Count), D=32/N;
        float partial[N] = {};
#pragma unroll
        for(int i=0;i<Rows*Count;i++) partial[i]=z[i%Rows][i/Rows];
        float value=finishTile<N>(partial,lane);
        int column=(lane/D)%Rows, token=lane/(D*Rows);
#pragma unroll
        for(int i=0;i<Count;i++)
            if (lane%D==0 && token==i && (i!=3 || ids[3]!=ids[2]))
                routed[ids[i]*2048+row+column]=value;
        return;
    } else if constexpr(Finish==1 || (Finish==4 && Count>1)) {
#pragma unroll
        for(int i=0;i<Count;i++) {
            float partial[Rows];
#pragma unroll
            for(int r=0;r<Rows;r++) partial[r]=z[r][i];
            float value=finishTile<Rows>(partial,lane);
            if(lane%(32/Rows)==0 && (i!=3 || ids[3]!=ids[2]))
                routed[ids[i]*2048+row+lane/(32/Rows)]=value;
        }
    } else {
#pragma unroll
        for(int r=0;r<Rows;r++)
#pragma unroll
        for(int i=0;i<Count;i++) {
            float value=warpSum(z[r][i]);
            if (!lane && (i!=3 || ids[3]!=ids[2])) routed[ids[i]*2048+row+r]=value;
        }
    }
}

// Select how many contiguous row CTAs to visit before changing expert.
template<int Type,int Threads,int Blocks,int U,int Mode,int Rows,int Stripe,int Finish=0,int QuadRows=Rows,int Triple=0>
__global__ void __launch_bounds__(Threads,Blocks) rowDown(
        Bank bank,B shared,C x,F routed,F dense,const int *ids,const int *peer,int routes) {
    static_assert(65536 % (Threads * Rows) == 0);
    static_assert((65536 / (Threads * Rows)) % (Stripe ? Stripe : 1) == 0);
    int slot=blockIdx.y,group=blockIdx.x;
    if constexpr(Stripe) {
        int idx=blockIdx.y*gridDim.x+blockIdx.x;
        slot=(idx/Stripe)%gridDim.y;
        group=(idx/(Stripe*gridDim.y))*Stripe+idx%Stripe;
    }
    int row=(group*(Threads/32)+threadIdx.x/32)*Rows;
    if (slot>=routes) {
        int t=slot-routes;
#pragma unroll
        for (int r=0;r<Rows;++r) {
            float v=packedDot<512,2048>(shared,x+t*9216+4096,row+r);
            if (!(threadIdx.x&31)) dense[t*2048+row+r]=v;
        }
        return;
    }
    int mate=peer[slot];
    if(mate<0) return;
    B w=bank.base+bank.offset(2,bank.slots)+size_t(ids[slot])*bank.down;
    if(mate==slot) downRows<Type,1,U,Mode,Rows,Finish>(w,x,routed,slot,mate,row);
    else if(mate<256) downRows<Type,2,U,Mode,Rows,Finish>(w,x,routed,slot,mate,row);
    else if (Triple == 1 || (Triple == 2 && ((mate >> 8) & 255) == (mate >> 16)))
        downRows<Type,3,U,Mode,Rows,Finish>(w,x,routed,slot,mate,row);
    else {
        static_assert(Rows%QuadRows==0);
#pragma unroll 1
        for(int part=0;part<Rows;part+=QuadRows)
            downRows<Type,4,U,Mode,QuadRows,Finish>(w,x,routed,slot,mate,row+part);
    }
}
