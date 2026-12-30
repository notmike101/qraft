#pragma once
// Dynamic Q5_K_M has 30 dense Q6_K Gated DeltaNet inputs. Pack each
// 64-row stripe once without changing its byte count or scale precision.
namespace dense_six {
constexpr int N=2048, M=12288;
inline void pack(B src, Byte *scratch) {
    packHead<<<M,256>>>(src,scratch);
    recodeSix<HeadBlocks><<<M,256>>>(scratch);
    CHECK(cudaMemcpy(const_cast<Byte *>(src),scratch,size_t(M)*1680,cudaMemcpyDeviceToDevice));
}

// One warp processes a 32-output tile in prefill. Verification uses the
// same dequantization and per-lane FMA chain with just the requested rows.
template<int T, int R>
__global__ void __launch_bounds__(128,3) project(B w, C x, F y, int batch) {
    constexpr bool panel=T==16;
    static_assert((panel && R*T==32) || (!panel && R==1));
    int row=(blockIdx.x*4 + threadIdx.x/32)*R;
    int l=threadIdx.x%32;
    int pos=blockIdx.y*T;
    B tile=w+size_t(row/HeadRows)*HeadBytes;
    float sum[R*T]={};
#pragma unroll 1
    for (int k=0; k<8; ++k) {
        unsigned q[R],hi[R];
        uint2 sc[R];
        float d[R];
#pragma unroll
        for (int r=0; r<R; ++r) {
            int b=(row%HeadRows+r)*8+k;
            q[r]=reinterpret_cast<const unsigned *>(tile)[b*32+l];
            hi[r]=reinterpret_cast<const unsigned short *>(tile+128*HeadBlocks)[b*32+l];
            sc[r]=reinterpret_cast<const uint2 *>(tile+192*HeadBlocks)[b*2+l/16];
            d[r]=__half2float(reinterpret_cast<const half *>(tile+208*HeadBlocks)[b]);
        }
#pragma unroll
        for (int j=0; j<8; ++j) {
            int col=k*256+j*32+l;
            float in[T];
            if constexpr(panel) {
#pragma unroll
                for (int t=0; t<T; t+=4) {
                    auto v=reinterpret_cast<const float4 *>(x)[(pos+t)/4*N+col];
                    in[t]=v.x; in[t+1]=v.y; in[t+2]=v.z; in[t+3]=v.w;
                }
            } else {
#pragma unroll
                for (int t=0; t<T; ++t)
                    in[t]=pos+t<batch?x[(pos+t)*N+col]:0.f;
            }
#pragma unroll
            for (int r=0; r<R; ++r) {
                float weight=d[r]*sixValue<0>(q[r],hi[r],sc[r],j);
#pragma unroll
                for (int t=0; t<T; ++t)
                    sum[t*R+r]+=weight*in[t];
            }
        }
    }
    if constexpr(panel) {
        float v=reduceScatter<16>(sum,l);
        y[(pos+l/R)*M+row+l%R]=v;
    } else {
#pragma unroll
        for (int t=0; t<T; ++t) {
            float v=warpSum(sum[t]);
            if (!l && pos+t<batch) y[(pos+t)*M+row]=v;
        }
    }
}

inline void launch(cudaStream_t s, B w, C x, F y, F temp, int b) {
    require(b>0,"empty Q6 projection");
    if (b>=16 && b%16==0) {
        auto panel=reinterpret_cast<float4 *>(temp);
        zipPositions<4,N><<<dim3(8,b/4),256,0,s>>>(x,panel);
        project<16,2><<<dim3(M/8,b/16),128,0,s>>>(w,temp,y,b);
    } else if (b==1)
        project<1,1><<<M/4,128,0,s>>>(w,x,y,b);
    else if (b==2)
        project<2,1><<<M/4,128,0,s>>>(w,x,y,b);
    else if (b<=4)
        project<4,1><<<M/4,128,0,s>>>(w,x,y,b);
    else
        project<8,1><<<dim3(M/4,(b+7)/8),128,0,s>>>(w,x,y,b);
}
}
