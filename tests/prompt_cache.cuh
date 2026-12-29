#pragma once

// The load policies are test-only. Keep the reference dispatch and its
// binary fingerprint intact. Only the packed code reads receive a hint.
namespace prompt_cache {
template<int N,int Policy>
__global__ void __launch_bounds__(128,3)
product(B w, const float4 *__restrict__ x, F y, int m) {
    int lane = threadIdx.x%32, first = blockIdx.y*16;
    int row = (blockIdx.z*gridDim.x+blockIdx.x)*16 + threadIdx.x/32*4;
    auto codes = reinterpret_cast<const unsigned *>(w) + row*(N/4) + lane;
    auto scales = reinterpret_cast<const uint2 *>(w + N*m) + row*(N/128);
    float acc[16][4] = {};
#pragma unroll 4
    for (int k=0; k<N/128; ++k) {
        unsigned q[4];
        uint2 d[4];
#pragma unroll
        for (int r=0; r<4; ++r) {
            if constexpr (Policy==4)
                q[r] = __ldg(codes+r*(N/4)+k*32);
            else
                q[r] = stream_narrow::projectionCode<Policy>(codes+r*(N/4)+k*32);
            d[r] = scales[r*(N/128)+k];
        }
#pragma unroll
        for (int f=0; f<4; ++f) {
            float4 v[4];
#pragma unroll
            for (int p=0; p<4; ++p)
                v[p] = x[(first/4+p)*N+k*128+32*f+lane];
#pragma unroll
            for (int r=0; r<4; ++r) {
                unsigned bits = (f<2 ? d[r].x : d[r].y) >> (16*(f%2));
                float scale = __half2float(__ushort_as_half(bits & 65535));
                float code = float((signed char)(q[r] >> (8*f)));
#pragma unroll
                for (int p=0; p<4; ++p) {
                    acc[4*p][r]   += v[p].x * scale * code;
                    acc[4*p+1][r] += v[p].y * scale * code;
                    acc[4*p+2][r] += v[p].z * scale * code;
                    acc[4*p+3][r] += v[p].w * scale * code;
                }
            }
        }
    }
#pragma unroll
    for (int offset=0; offset<64; offset+=32) {
        float vals[32];
#pragma unroll
        for (int j=0; j<32; ++j)
            vals[j] = acc[(offset+j)/4][j%4];
        y[(first+(offset+lane)/4)*m+row+lane%4] = reduceScatter<16>(vals,lane);
    }
}

template<int N>
void run(const replay::Product &p,int arm) {
    dim3 grid(4,16,p.m/64);
    switch (arm) {
        case 0: p.launch(); break;
#ifdef QRAFT_CACHE_CONTROL
        // Measure the probe loop with its ordinary load, the same
        // streaming specialization as v165, and a read-only load.
        case 1: product<N,0><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
        case 2: product<N,2><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
        case 3: product<N,4><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
#else
        case 1: product<N,1><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
        case 2: product<N,2><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
        case 3: product<N,3><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
#endif
    }
}
}
