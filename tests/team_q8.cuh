#pragma once
#include "replay_products.cuh"

// Four warps own the same four output rows and disjoint 16-position tiles.
// Producer warp u expands feature group u. Each lane still owns k % 32.
namespace team_q8 {
template<int N, int Mode>
__global__ void __launch_bounds__(128,3)
product(B w, const float4 *__restrict__ x, F y, int m) {
    static_assert(N%512==0 && Mode>=1 && Mode<=3);
    constexpr bool shareScale = Mode>=2;
    constexpr int planes = Mode==3 ? 2 : 1;
    __shared__ float4 decoded[planes][4][4][32];
    __shared__ float4 scaleTile[planes][4][4];
    const int lane = threadIdx.x%32, warp = threadIdx.x/32;
    const int row = (blockIdx.z*gridDim.x+blockIdx.x)*4;
    const int first = (blockIdx.y*4+warp)*16;
    auto codes = reinterpret_cast<const unsigned *>(w) + row*(N/4) + lane;
    auto scales = reinterpret_cast<const uint2 *>(w+N*m) + row*(N/128);
    auto panel = x + first/4*N + lane;
    float acc[16][4] = {};
#pragma unroll 1
    for (int base=0; base<N/128; base+=4) {
        int plane = (base/4)%planes;
        int k = base+warp;
#pragma unroll
        for (int r=0; r<4; ++r) {
            unsigned q = codes[r*(N/4)+k*32];
            decoded[plane][warp][r][lane] = make_float4(
                float((signed char)q),float((signed char)(q>>8)),
                float((signed char)(q>>16)),float((signed char)(q>>24)));
            if constexpr (shareScale) {
                if (lane==0) {
                    uint2 d = scales[r*(N/128)+k];
                    scaleTile[plane][warp][r] = make_float4(
                        __half2float(__ushort_as_half(d.x & 65535)),__half2float(__ushort_as_half(d.x>>16)),
                        __half2float(__ushort_as_half(d.y & 65535)),__half2float(__ushort_as_half(d.y>>16)));
                }
            }
        }
        // Also fences previous consumers before a second plane is reused.
        __syncthreads();
#pragma unroll
        for (int u=0; u<4; ++u) {
            float q[4][4], d[4][4];
#pragma unroll
            for (int r=0; r<4; ++r) {
                float4 word = decoded[plane][u][r][lane];
                q[r][0]=word.x; q[r][1]=word.y; q[r][2]=word.z; q[r][3]=word.w;
                if constexpr (shareScale) {
                    float4 s = scaleTile[plane][u][r];
                    d[r][0]=s.x; d[r][1]=s.y; d[r][2]=s.z; d[r][3]=s.w;
                } else {
                    uint2 s = scales[r*(N/128)+base+u];
#pragma unroll
                    for (int f=0; f<4; ++f) {
                        unsigned bits = (f<2 ? s.x : s.y)>>(16*(f%2));
                        d[r][f] = __half2float(__ushort_as_half(bits & 65535));
                    }
                }
            }
#pragma unroll
            for (int f=0; f<4; ++f) {
                float v[16];
#pragma unroll
                for (int t=0; t<4; ++t) {
                    float4 a = panel[t*N+(base+u)*128+f*32];
                    v[t*4]=a.x; v[t*4+1]=a.y; v[t*4+2]=a.z; v[t*4+3]=a.w;
                }
#pragma unroll
                for (int r=0; r<4; ++r) {
#pragma unroll
                    for (int t=0; t<16; ++t)
                        acc[t][r] += v[t]*d[r][f]*q[r][f];
                }
            }
        }
        if constexpr (planes==1) __syncthreads();
    }
#pragma unroll
    for (int offset=0; offset<64; offset+=32) {
        float v[32];
#pragma unroll
        for (int j=0; j<32; ++j) v[j]=acc[(offset+j)/4][j%4];
        y[(first+(offset+lane)/4)*m+row+lane%4] = reduceScatter<16>(v,lane);
    }
}

template<int Mode>
void launch(const replay::Product &p) {
    dim3 grid(16,4,p.m/64);
    if (p.n==2048)
        product<2048,Mode><<<grid,128>>>(p.w,p.x,p.y,p.m);
    else
        product<4096,Mode><<<grid,128>>>(p.w,p.x,p.y,p.m);
}

// Limit racecheck to one complete CTA per arm and reduction length.
// Check every touched result and the entire surrounding output canary.
template<int N>
void checkTile(const replay::Product &p) {
    require(p.n==N,"tile shape");
    vector<unsigned> output(p.ref.size()+64);
    for (int mode=1; mode<=3; ++mode) {
        CHECK(cudaMemset(p.y,255,output.size()*sizeof(unsigned)));
        if (mode==1) product<N,1><<<1,128>>>(p.w,p.x,p.y,p.m);
        if (mode==2) product<N,2><<<1,128>>>(p.w,p.x,p.y,p.m);
        if (mode==3) product<N,3><<<1,128>>>(p.w,p.x,p.y,p.m);
        CHECK(cudaMemcpy(output.data(),p.y,output.size()*sizeof(unsigned),cudaMemcpyDeviceToHost));
        for (size_t i=0; i<output.size(); ++i) {
            unsigned expected = ~0u;
            if (i/p.m<64 && i%p.m<4)
                memcpy(&expected,&p.ref[i],sizeof(expected));
            require(output[i]==expected,"team tile output or canary");
        }
    }
}
} // namespace team_q8
