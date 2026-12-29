#pragma once

// Four output rows share an activation panel and execute in the same warp.
// Repack codes (bit 0) and/or scales (bit 1) into row-adjacent vectors.
// Neither the precision nor the feature order within a lane changes.
namespace row_words {
using replay::Product;
inline Byte *scratch;

template<int Mode>
__global__ void repack(B src, int n, int m, Byte *dst) {
    int i = blockIdx.x*256 + threadIdx.x;
    int cells = n*m;
    if constexpr (Mode&1) {
        const unsigned *q = reinterpret_cast<const unsigned *>(src);
        int stride = n/4;
        int j = (i/stride)*4*stride + i%stride;
        reinterpret_cast<uint4 *>(dst)[i] = make_uint4(q[j],q[j+stride],q[j+2*stride],q[j+3*stride]);
    }
    if constexpr (Mode&2) {
        if (i>=cells/512) return;
        const uint2 *d = reinterpret_cast<const uint2 *>(src+cells);
        int stride = n/128;
        int j = (i/stride)*4*stride + i%stride;
        auto out = reinterpret_cast<uint2 *>(dst+(Mode==3 ? cells : 0));
#pragma unroll
        for (int r=0;r<4;r++) out[4*i+r] = d[j+r*stride];
    }
}

template<int N,int Mode>
__global__ void __launch_bounds__(128,3) project(B w, B tmp, const float4 *__restrict__ x, F y, int m) {
    const int lane = threadIdx.x%32;
    const int group = (blockIdx.z*gridDim.x+blockIdx.x)*4+threadIdx.x/32;
    const int row = 4*group, first = blockIdx.y*16;
    float acc[16][4]={};
#pragma unroll 4
    for (int k=0;k<N/128;k++) {
        unsigned q[4];
        uint2 d[4];
        if constexpr (Mode&1) {
            uint4 v = reinterpret_cast<const uint4 *>(tmp)[group*(N/4)+k*32+lane];
            q[0]=v.x; q[1]=v.y; q[2]=v.z; q[3]=v.w;
        } else {
#pragma unroll
            for (int r=0;r<4;r++)
                q[r]=reinterpret_cast<const unsigned *>(w)[(row+r)*(N/4)+k*32+lane];
        }
        if constexpr (Mode&2) {
            auto scale = reinterpret_cast<const uint4 *>(tmp+(Mode==3 ? N*m : 0));
#pragma unroll
            for (int i=0;i<2;i++) {
                uint4 v = scale[(group*(N/128)+k)*2+i];
                d[2*i]=make_uint2(v.x,v.y);
                d[2*i+1]=make_uint2(v.z,v.w);
            }
        } else {
#pragma unroll
            for (int r=0;r<4;r++)
                d[r]=reinterpret_cast<const uint2 *>(w+N*m)[(row+r)*(N/128)+k];
        }
#pragma unroll
        for (int f=0;f<4;f++) {
            float4 v[4];
#pragma unroll
            for (int p=0;p<4;p++) v[p]=x[(first/4+p)*N+k*128+32*f+lane];
#pragma unroll
            for (int r=0;r<4;r++) {
                unsigned bits=(f<2 ? d[r].x : d[r].y)>>(16*(f%2));
                float scale=__half2float(__ushort_as_half(bits & 65535));
                float code=float((signed char)(q[r]>>(8*f)));
#pragma unroll
                for (int p=0;p<4;p++) {
                    acc[p*4][r]+=v[p].x*scale*code;
                    acc[p*4+1][r]+=v[p].y*scale*code;
                    acc[p*4+2][r]+=v[p].z*scale*code;
                    acc[p*4+3][r]+=v[p].w*scale*code;
                }
            }
        }
    }
#pragma unroll
    for (int offset=0;offset<64;offset+=32) {
        float vals[32];
#pragma unroll
        for (int j=0;j<32;j++) vals[j]=acc[(offset+j)/4][j%4];
        y[(first+(offset+lane)/4)*m+row+lane%4]=reduceScatter<16>(vals,lane);
    }
}

void prepare(const Product &p,int arm) {
    int cells=p.n*p.m;
    switch (arm) {
        case 1: repack<1><<<cells/4096,256>>>(p.w,p.n,p.m,scratch); break;
        case 2: repack<2><<<cells/131072,256>>>(p.w,p.n,p.m,scratch); break;
        case 3: repack<3><<<cells/4096,256>>>(p.w,p.n,p.m,scratch); break;
    }
}

template<int N> void run(const Product &p,int arm) {
    dim3 grid(4,16,p.m/64);
    switch (arm) {
        case 0: p.launch(); break;
        case 1: project<N,1><<<grid,128>>>(p.w,scratch,p.x,p.y,p.m); break;
        case 2: project<N,2><<<grid,128>>>(p.w,scratch,p.x,p.y,p.m); break;
        case 3: project<N,3><<<grid,128>>>(p.w,scratch,p.x,p.y,p.m); break;
    }
}

void launch(const Product &p,int arm) {
    if (p.n==2048) run<2048>(p,arm);
    else run<4096>(p,arm);
}
}
