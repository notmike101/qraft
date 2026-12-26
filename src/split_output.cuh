#pragma once
#include "warp_finish.cuh"

// One warp computes R adjacent output rows for P positions. Neighboring
// warps can consume the same coefficients on different position groups.
// x is in packInputs order except for the direct single-position path.
template<int K, int T, int R, int P, int U, int Mode=0>
__device__ __forceinline__ void outputRows(B w, C x, F y, int m, int row, int token) {
    static_assert(T%P==0 && (R==1 || R==2 || R==4));
    constexpr int columns=P==3?4:P==6?8:P, N=R*columns, stride=32/N;
    static_assert(N<=32 && (N&(N-1))==0);
    int lane=threadIdx.x%32;
    auto q=(const char4 *)w+row*(K/4);
    auto scales=(const uint2 *)(w+m*K)+row*(K/128);
    float z[N]={};
#pragma unroll U
    for(int j=0;j<K/128;j++) {
        float4 in[P];
#pragma unroll
        for(int t=0;t<P;t++) {
            if constexpr(T==1) {
                auto a=x+128*j+lane;
                in[t]=make_float4(a[0],a[32],a[64],a[96]);
            } else in[t]=((const float4 *)x)[(token+t)*(K/4)+j*32+lane];
        }
#pragma unroll
        for(int r=0;r<R;r++) {
            auto s=scales[r*(K/128)+j];
            auto code=q[r*(K/4)+j*32+lane];
            float d[4]={__half2float(__ushort_as_half(s.x&65535)),__half2float(__ushort_as_half(s.x>>16)),
                        __half2float(__ushort_as_half(s.y&65535)),__half2float(__ushort_as_half(s.y>>16))};
#pragma unroll
            for(int k=0;k<4;k++) {
                float v;
                if constexpr(Mode==1) {
                    unsigned word;
                    memcpy(&word,&code,4);
                    word^=0x80808080u;
                    v=__uint_as_float(__byte_perm(0x4b000000u,word,0x3004u+k))-8388736.f;
                } else v=float(k==0?code.x:k==1?code.y:k==2?code.z:code.w);
#pragma unroll
                for(int t=0;t<P;t++) {
                    auto a=in[t];
                    float act=k==0?a.x:k==1?a.y:k==2?a.z:a.w;
                    z[t*R+r]+=act*d[k]*v;
                }
            }
        }
    }
    float result=finishTile<N>(z,lane);
    int id=lane/stride;
    if(lane%stride==0 && id<R*P) y[(token+id/R)*m+row+id%R]=result;
}

template<int T,int R,int P,int U,int Mode=0>
__global__ void splitOutput(B w,C x,F y) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    outputRows<4096,T,R,P,U,Mode>(w,x,y,2048,warp/(T/P)*R,warp%(T/P)*P);
}

template<int T,int R,int P,int U,int Threads,int Mode=0>
inline void launchOutput(cudaStream_t s,B w,C input,F out,float4 *buf) {
    static_assert(2048%(R*(Threads/32))==0);
    if constexpr (T != 1) {
        if (input != reinterpret_cast<C>(buf))
            packInputs<<<dim3(8,T),128,0,s>>>(input,buf,4096,4096);
    }
    splitOutput<T,R,P,U,Mode><<<2048/R*(T/P)/(Threads/32),Threads,0,s>>>(
        w,T==1?input:(C)buf,out);
}
