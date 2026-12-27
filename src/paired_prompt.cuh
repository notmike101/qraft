#pragma once
#include "zipped_prompt.cuh"

// Pull the operands for two successive K groups into registers before
// consuming either. Production uses the original weight layout. The
// separate load-width experiments instantiate the other variants.
namespace pair_words {
template<int N, int U, int Blocks, bool Pair, bool VectorScale, bool Bias>
__global__ void __launch_bounds__(128,Blocks)
twoWords(B w, const float4 *__restrict__ x, F y, int m) {
    static_assert(N%256==0);
    int lane = threadIdx.x%32;
    int row = 16*(blockIdx.z*gridDim.x+blockIdx.x)+(threadIdx.x/32)*4;
    int first = blockIdx.y*16;
    auto words = reinterpret_cast<const unsigned *>(w);
    B factors = w+N*m;
    float acc[16][4] = {};
#pragma unroll U
    for (int k=0; k<N/256; ++k) {
        uint2 q[4];
        uint4 d[4];
#pragma unroll
        for (int r=0; r<4; ++r) {
            int p = (row+r)*(N/256)+k;
            if constexpr (Pair)
                q[r] = reinterpret_cast<const uint2 *>(words)[p*32+lane];
            else
                q[r] = make_uint2(words[p*64+lane],words[p*64+lane+32]);
            if constexpr (VectorScale)
                d[r] = reinterpret_cast<const uint4 *>(factors)[p];
            else {
                auto scale = reinterpret_cast<const uint2 *>(factors)+2*p;
                uint2 a = scale[0], b = scale[1];
                d[r] = make_uint4(a.x,a.y,b.x,b.y);
            }
        }
#pragma unroll
        for (int f=0; f<8; ++f) {
            float v[16];
#pragma unroll
            for (int i=0; i<4; ++i) {
                float4 a = x[(first/4+i)*N + 256*k+32*f+lane];
                v[4*i] = a.x;
                v[4*i+1] = a.y;
                v[4*i+2] = a.z;
                v[4*i+3] = a.w;
            }
#pragma unroll
            for (int r=0; r<4; ++r) {
                unsigned packed = f<4 ? q[r].x : q[r].y;
                unsigned pair = f<2 ? d[r].x : f<4 ? d[r].y : f<6 ? d[r].z : d[r].w;
                float scale = __half2float(__ushort_as_half((pair>>(16*(f%2)))&65535));
                float code = f%4==0 ? expandQ8<0,Bias>(packed) : f%4==1 ? expandQ8<1,Bias>(packed) :
                             f%4==2 ? expandQ8<2,Bias>(packed) : expandQ8<3,Bias>(packed);
#pragma unroll
                for (int j=0; j<16; ++j)
                    acc[j][r] += v[j]*scale*code;
            }
        }
    }
#pragma unroll
    for (int i=0; i<64; i+=32) {
        float vals[32];
#pragma unroll
        for (int j=0; j<32; ++j)
            vals[j] = acc[(i+j)/4][j%4];
        y[(first+(i+lane)/4)*m+row+lane%4] = reduceScatter<16>(vals,lane);
    }
}

inline void project(cudaStream_t s, B w, C x, F y, F temp, int m, int b) {
    auto panel = reinterpret_cast<float4 *>(temp);
    zipPositions<4,2048><<<dim3(8,b/4),256,0,s>>>(x,panel);
    twoWords<2048,2,3,false,false,false><<<dim3(4,b/16,m/64),128,0,s>>>(w,panel,y,m);
}
}
