#pragma once
#include "signed_six.cuh"
#include "warp_finish.cuh"

// Each warp computes Rows consecutive vocabulary rows. The input tile is
// common to these rows, but d and the running sums are private to each row.
// Keep (x*d)*weight in this order to match signedHead's FP32 rounding.
template<int T,int Rows,int U,int Mode,int Blocks,int Order=0>
__global__ void __launch_bounds__(128,Blocks) tileHead(B src,C x,F out) {
    constexpr int N=Rows*(T==3?4:T==6?8:T),step=32/N;
    static_assert(Rows==1 || Rows==2 || Rows==4 || Rows==8);
    static_assert(N<=32);
    static_assert(T==1 || T==2 || T==3 || T==4 || T==6 || T==8);
    int lane=threadIdx.x%32, first=(4*blockIdx.x+threadIdx.x/32)*Rows;
    B tile=src+size_t(first/64)*(512*210);
    float z[N]={};
#pragma unroll U
    for(int j=0;j<8;j++) {
        unsigned q[Rows],hi[Rows];
        uint2 s[Rows];
        float d[Rows];
#pragma unroll
        for(int r=0;r<Rows;r++) {
            int b=(first%64+r)*8+j;
            q[r]=((const unsigned *)tile)[b*32+lane];
            hi[r]=((const unsigned short *)(tile+128*512))[b*32+lane];
            s[r]=((const uint2 *)(tile+192*512))[b*2+lane/16];
            d[r]=__half2float(((const half *)(tile+208*512))[b]);
        }
#pragma unroll
        for(int g=0;g<2;g++) {
            float4 in[T];
#pragma unroll
            for(int t=0;t<T;t++) {
                if constexpr(T==1) {
                    C v=x+j*256+g*128+lane;
                    in[t]=make_float4(v[0],v[32],v[64],v[96]);
                } else in[t]=((const float4 *)x)[t*512+j*64+g*32+lane];
            }
#pragma unroll
            for(int r=0;r<Rows;r++) {
                float w[4];
#pragma unroll
                for(int k=0;k<4;k++) w[k]=sixValue<Mode>(q[r],hi[r],s[r],g*4+k);
#pragma unroll
                for(int i=0;i<4*T;i++) {
                    int k=Order?i%4:i/T, t=Order?i/4:i%T;
                    float4 a=in[t];
                    float v=k==0?a.x:k==1?a.y:k==2?a.z:a.w;
                    z[t*Rows+r]+=v*d[r]*w[k];
                }
            }
        }
    }
    float value=finishTile<N>(z,lane);
    int id=lane/step;
    if(lane%step==0 && id<Rows*T) out[(id/Rows)*248320+first+id%Rows]=value;
}

// Selected fast_head variants. The scalar verifier keeps its original kernel.
template<int T>
inline void launchTileHead(cudaStream_t stream, B w, C x, F out) {
    static_assert(T==2 || T==3 || T==4 || T==6 || T==8);
    constexpr int rows=T==3?8:4, mode=T==3 || T==8?2:0;
    constexpr int blocks=T==3?2:1, order=T==4?1:0;
    tileHead<T,rows,1,mode,blocks,order><<<62080/rows,128,0,stream>>>(w,x,out);
}
