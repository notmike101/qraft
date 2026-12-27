#pragma once
#include "../src/zipped_prompt.cuh"
#include <cuda_pipeline.h>

// The native 4 x 16 tile assigns each warp different output rows but the
// same activation panel. Test CTA reuse separately from scale conversion.
namespace activation_test {
constexpr int arms = 15;

__global__ void expandScales(const ushort4 *in, float4 *out) {
    int k = blockIdx.x * 256 + threadIdx.x;
    ushort4 a = in[k];
    out[k] = make_float4(__half2float(__ushort_as_half(a.x)), __half2float(__ushort_as_half(a.y)),
                         __half2float(__ushort_as_half(a.z)), __half2float(__ushort_as_half(a.w)));
}

template<int N, int Threads>
__device__ __forceinline__ void loadStrip(float4 *dst, const float4 *src) {
    static_assert(Threads == 64 || Threads == 128 || Threads == 256);
#pragma unroll
    for (int i=0; i<512; i+=Threads) {
        int j = i + threadIdx.x;
        __pipeline_memcpy_async(dst+j,src+(j/128)*N+j%128,16);
    }
    __pipeline_commit();
}

// Mode 0 reads activations directly. Mode 1 waits for a single shared
// panel. Mode 2 starts the next panel after the CTA has released its
// previous contents. Every lane keeps its k%32 sequence in all three.
template<int N, int Threads, int Blocks, int Mode, int Unroll, bool Expanded>
__global__ void __launch_bounds__(Threads,Blocks)
sharedInput(B w, const float4 *__restrict__ x, F y, int m, const float4 *__restrict__ expanded) {
    static_assert(Mode>=0 && Mode<=2);
    __shared__ float4 strip[Mode ? Mode*512 : 1];
    int lane = threadIdx.x%32;
    int row = ((blockIdx.z*gridDim.x+blockIdx.x)*(Threads/32)+threadIdx.x/32)*4;
    int first = blockIdx.y*16;
    auto codes = reinterpret_cast<const unsigned *>(w) + row*(N/4)+lane;
    auto scales = reinterpret_cast<const uint2 *>(w+N*m) + row*(N/128);
    const float4 *base = x+(first/4)*N;
    float accum[16][4] = {};
    if constexpr (Mode==2)
        loadStrip<N,Threads>(strip,base);
#pragma unroll Unroll
    for (int k=0; k<N/128; ++k) {
        unsigned q[4];
        uint2 d[4];
        float4 e[4];
#pragma unroll
        for (int r=0; r<4; ++r) {
            q[r] = codes[r*(N/4)+k*32];
            if constexpr (Expanded)
                e[r] = expanded[(row+r)*(N/128)+k];
            else
                d[r] = scales[r*(N/128)+k];
        }
        if constexpr (Mode==1)
            loadStrip<N,Threads>(strip,base+k*128);
        if constexpr (Mode) {
            __pipeline_wait_prior(0);
            __syncthreads();
        }
        int offset = Mode==2 ? (k%2)*512 : 0;
        if constexpr (Mode==2)
            if (k+1<N/128)
                loadStrip<N,Threads>(strip+512-offset,base+(k+1)*128);
#pragma unroll
        for (int f=0; f<4; ++f) {
            float v[16];
#pragma unroll
            for (int p=0; p<4; ++p) {
                float4 a;
                if constexpr (Mode)
                    a = strip[offset+p*128+32*f+lane];
                else
                    a = base[p*N+k*128+32*f+lane];
                v[4*p] = a.x;
                v[4*p+1] = a.y;
                v[4*p+2] = a.z;
                v[4*p+3] = a.w;
            }
#pragma unroll
            for (int r=0; r<4; ++r) {
                float scale;
                if constexpr (Expanded)
                    scale = f==0 ? e[r].x : f==1 ? e[r].y : f==2 ? e[r].z : e[r].w;
                else {
                    unsigned bits = (f < 2 ? d[r].x : d[r].y) >> (16*(f%2));
                    scale = __half2float(__ushort_as_half(bits & 65535));
                }
                float code = float((signed char)(q[r] >> (8*f)));
#pragma unroll
                for (int p=0; p<16; ++p)
                    accum[p][r] += v[p]*scale*code;
            }
        }
        if constexpr (Mode==1)
            __syncthreads();
    }
#pragma unroll
    for (int off=0; off<64; off+=32) {
        float values[32];
#pragma unroll
        for (int i=0; i<32; ++i)
            values[i] = accum[(off+i)/4][i%4];
        y[(first+(off+lane)/4)*m+row+lane%4] = reduceScatter<16>(values,lane);
    }
}

template<int N, int Threads, int Blocks, int Mode, int Unroll, bool Expanded>
void product(B w, C x, F y, F temp, int m, int batch) {
    auto panel = reinterpret_cast<float4 *>(temp);
    zipPositions<4,N><<<dim3(N/256,batch/4),256>>>(x,panel);
    auto scales = reinterpret_cast<float4 *>(temp+batch*N);
    if constexpr (Expanded)
        expandScales<<<N*m/(128*256),256>>>(reinterpret_cast<const ushort4 *>(w+N*m),scales);
    dim3 grid(4,batch/16,m/(4*4*(Threads/32)));
    sharedInput<N,Threads,Blocks,Mode,Unroll,Expanded><<<grid,Threads>>>(w,panel,y,m,scales);
}

template<int N>
void run(int arm, B w, C x, F y, F temp, int m, int batch) {
    require(m%128==0 && batch%16==0 && N*m%(128*256)==0 && N*batch+N*m/32 <= 16384*batch,
            "activation probe workspace");
    switch (arm) {
    case 0: return zipProjection<N,4,4,16,4,3,4>(nullptr,w,x,y,temp,m,batch);
#define PROBE_ARM(I,H,B,M,U,E) case I: return product<N,H,B,M,U,E>(w,x,y,temp,m,batch)
        PROBE_ARM(1,128,3,0,4,false);
        PROBE_ARM(2,128,3,0,4,true);
        PROBE_ARM(3,128,3,0,2,true);
        PROBE_ARM(4,128,3,1,1,false);
        PROBE_ARM(5,128,3,2,1,false);
        PROBE_ARM(6,128,3,2,2,false);
        PROBE_ARM(7,128,3,2,4,false);
        PROBE_ARM(8,128,3,2,2,true);
        PROBE_ARM(9,128,4,2,2,false);
        PROBE_ARM(10,64,6,2,2,false);
        PROBE_ARM(11,256,2,2,2,false);
        PROBE_ARM(12,256,2,2,2,true);
        PROBE_ARM(13,256,2,1,2,false);
        PROBE_ARM(14,256,2,0,4,false);
#undef PROBE_ARM
    }
}
}
