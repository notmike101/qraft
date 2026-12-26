#pragma once
// Store eight signed Q6 codes per lane in the original 48 bits. Keep both
// aligned planes and the scale arrays, so no extra persistent storage is needed.
__device__ __forceinline__ uint2 signedCodes(unsigned q,unsigned hi) {
    unsigned u[2]={};
#pragma unroll
    for(int i=0;i<8;i++) {
        unsigned lo=q>>(16*(i/4)+8*(i%2)+4*((i/2)%2));
        unsigned code=((lo&15)|(((hi>>(2*i))&3)<<4))^32u;
        u[i/4]|=code<<(6*(i%4));
    }
    return make_uint2(u[0]|(u[1]<<24),u[1]>>8);
}
template<int Blocks>
__global__ void recodeSix(Byte *p) {
    int block=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    Byte *tile=p+size_t(block/Blocks)*(210*Blocks);
    int i=(block%Blocks)*32+(threadIdx.x&31);
    unsigned *q=(unsigned *)tile;
    auto h=(unsigned short *)(tile+128*Blocks);
    auto codes=signedCodes(q[i],h[i]);
    q[i]=codes.x;h[i]=(unsigned short)codes.y;
}
template<int Mode>
__device__ __forceinline__ float sixValue(unsigned q,unsigned h,uint2 s,int j) {
    // The second set spans both planes. Align the top code's sign
    // bit at bit 31, so the right shift sign-extends it to a full int.
    unsigned group=j<4?q<<8:__byte_perm(q,h,0x5430);
    int code=int(group<<(18-6*(j&3)))>>26;
    unsigned word=j<4?s.x:s.y;
    int scale=(signed char)(word>>(8*(j&3)));
    if constexpr(Mode&1)
        scale=(signed char)__byte_perm(word,0u,0x4440u+(j&3));
    int prod=code*scale;
    if constexpr(Mode&2)
        return __uint_as_float(0x4b400000u+unsigned(prod))-12582912.f;
    return float(prod);
}

template<int U,int T,int Mode,int Blocks=4>
__global__ void __launch_bounds__(128,Blocks) signedHead(B src,C x,F out) {
    int row=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    B tile=src+size_t(row/64)*(512*210);
    float sums[T]={};
#pragma unroll U
    for(int j=0;j<8;j++) {
        int b=(row%64)*8+j;
        unsigned q=((const unsigned *)tile)[b*32+l];
        unsigned hi=((const unsigned short *)(tile+128*512))[b*32+l];
        uint2 s=((const uint2 *)(tile+192*512))[b*2+l/16];
        float d=__half2float(((const half *)(tile+208*512))[b]);
#pragma unroll
        for(int g=0;g<2;g++) {
            float4 in[T];
#pragma unroll
            for(int t=0;t<T;t++) {
                if constexpr(T==1) {
                    auto v=x+j*256+g*128+l;
                    in[t]=make_float4(v[0],v[32],v[64],v[96]);
                } else in[t]=((const float4 *)x)[t*512+j*64+g*32+l];
            }
#pragma unroll
            for(int j2=0;j2<4;j2++) {
                float weight=sixValue<Mode>(q,hi,s,4*g+j2);
#pragma unroll
                for(int t=0;t<T;t++) {
                    auto a=in[t];
                    float v=j2==0?a.x:j2==1?a.y:j2==2?a.z:a.w;
                    sums[t]+=v*d*weight;
                }
            }
        }
    }
#pragma unroll
    for(int t=0;t<T;t++) {
        float sum=warpSum(sums[t]);
        if(!l) out[t*248320+row]=sum;
    }
}


// Compare reusing the four unpacked weights across each activation vector
// with an eight-code loop that keeps all input vectors live.
template<int U,int T,int Mode,int Order,int Blocks=4>
__global__ void __launch_bounds__(128,Blocks) wideSix(B src,C x,F out) {
    int row=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    B tile=src+size_t(row/64)*(512*210);
    float sums[T]={};
#pragma unroll U
    for(int j=0;j<8;j++) {
        int b=(row%64)*8+j;
        unsigned q=((const unsigned *)tile)[b*32+l];
        unsigned hi=((const unsigned short *)(tile+128*512))[b*32+l];
        uint2 s=((const uint2 *)(tile+192*512))[b*2+l/16];
        float d=__half2float(((const half *)(tile+208*512))[b]);
        float4 in[T][2];
#pragma unroll
        for(int t=0;t<T;t++) {
#pragma unroll
            for(int g=0;g<2;g++) in[t][g]=((const float4 *)x)[t*512+j*64+g*32+l];
        }
        float w[8];
#pragma unroll
        for(int k=0;k<8;k++) w[k]=sixValue<Mode>(q,hi,s,k);
#pragma unroll
        for(int i=0;i<8*T;i++) {
            int k=Order==0?i/T:Order==1?i%8:4*(i/(4*T))+i%4;
            int t=Order==0?i%T:Order==1?i/8:(i/4)%T;
            float4 a=in[t][k/4];
            float v=k%4==0?a.x:k%4==1?a.y:k%4==2?a.z:a.w;
            sums[t]+=v*d*w[k];
        }
    }
#pragma unroll
    for(int t=0;t<T;t++) {
        float sum=warpSum(sums[t]);
        if(!l) out[t*248320+row]=sum;
    }
}
