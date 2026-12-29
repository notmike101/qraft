#pragma once

// Compare signed-byte expansion in registers on unchanged Q8_0 rows.
// All variants retain the FP32 activation * scale rounding point.
namespace byte_q8 {
template<int Field>
__device__ __forceinline__ float signExtend(unsigned q) {
    // PRMT's high selector bit repeats the sign bit of the source byte.
    constexpr unsigned mask = 0x8880u + 0x1111u*Field;
    int value;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(value) : "r"(q), "n"(mask));
    return float(value);
}

template<int Pair>
__device__ __forceinline__ float2 exactPair(unsigned biased) {
    // 0x6400 is 1024. Both 1024 + [0,255] and the difference from
    // 1152 are exactly representable. Only integer codes pass through half.
    unsigned bits = __byte_perm(biased,0x64u,Pair ? 0x4342u : 0x4140u);
    __half2 pair = __halves2half2(__ushort_as_half(bits & 65535),__ushort_as_half(bits >> 16));
    return __half22float2(__hsub2(pair,__float2half2_rn(1152.f)));
}

template<int Mode>
__device__ __forceinline__ float4 expand(unsigned q) {
    if constexpr (Mode == 1) {
        return make_float4(expandQ8<0,true>(q),expandQ8<1,true>(q),expandQ8<2,true>(q),expandQ8<3,true>(q));
    } else if constexpr (Mode == 2) {
        return make_float4(signExtend<0>(q),signExtend<1>(q),signExtend<2>(q),signExtend<3>(q));
    } else if constexpr (Mode == 3) {
        unsigned biased = q ^ 0x80808080u;
        float2 a = exactPair<0>(biased), b = exactPair<1>(biased);
        return make_float4(a.x,a.y,b.x,b.y);
    } else {
        // The low byte already converts directly. The compiler emits
        // PRMT followed by SHF for the second byte in the original path.
        static_assert(Mode >= 4 && Mode <= 6);
        float a = float((signed char)q), b = signExtend<1>(q);
        if constexpr (Mode == 4)
            return make_float4(a,b,signExtend<2>(q),signExtend<3>(q));
        if constexpr (Mode == 5)
            return make_float4(a,b,float((signed char)(q >> 16)),float((signed char)(q >> 24)));
        return make_float4(a,b,signExtend<2>(q),float(int(q) >> 24));
    }
}

#ifdef QRAFT_MIXED_BYTES
constexpr int firstMode = 4;
#else
constexpr int firstMode = 1;
#endif

__global__ void byteCheck(int *errors) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    // All 65,536 ordered pairs in each half, including adjacent sign changes.
    unsigned word = i | ((65535-i) << 16);
    float4 result[] = {expand<firstMode>(word),expand<firstMode+1>(word),expand<firstMode+2>(word)};
    for (float4 v : result) {
        float actual[] = {v.x,v.y,v.z,v.w};
        for (int j = 0; j < 4; ++j) {
            int byte = (word >> (8*j)) & 255;
            float ref = float(byte < 128 ? byte : byte-256);
            if (__float_as_uint(actual[j]) != __float_as_uint(ref))
                atomicAdd(errors,1);
        }
    }
}

inline void check(Arena &arena) {
    int *errors = arena.get<int>(1);
    CHECK(cudaMemset(errors,0,sizeof(int)));
    byteCheck<<<256,256>>>(errors);
    CHECK(cudaGetLastError());
    int count;
    CHECK(cudaMemcpy(&count,errors,sizeof(int),cudaMemcpyDeviceToHost));
    require(!count,"signed Q8 conversion mismatch");
}

template<int N, int Mode>
__global__ void __launch_bounds__(128,3)
product(B w, const float4 *__restrict__ x, F y, int m) {
    int lane = threadIdx.x%32, first = blockIdx.y*16;
    int row = (blockIdx.z*gridDim.x+blockIdx.x)*16 + threadIdx.x/32*4;
    auto codes = reinterpret_cast<const unsigned *>(w) + row*(N/4) + lane;
    auto scales = reinterpret_cast<const uint2 *>(w + N*m) + row*(N/128);
    float acc[16][4] = {};
#pragma unroll 4
    for (int k = 0; k < N/128; ++k) {
        float4 q[4];
        uint2 d[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            q[r] = expand<Mode>(codes[r*(N/4)+k*32]);
            d[r] = scales[r*(N/128)+k];
        }
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            float4 v[4];
#pragma unroll
            for (int p = 0; p < 4; ++p)
                v[p] = x[(first/4+p)*N+k*128+32*f+lane];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                unsigned bits = (f < 2 ? d[r].x : d[r].y) >> (16*(f%2));
                float scale = __half2float(__ushort_as_half(bits & 65535));
                float code = f==0 ? q[r].x : f==1 ? q[r].y : f==2 ? q[r].z : q[r].w;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    acc[4*p][r] += v[p].x * scale * code;
                    acc[4*p+1][r] += v[p].y * scale * code;
                    acc[4*p+2][r] += v[p].z * scale * code;
                    acc[4*p+3][r] += v[p].w * scale * code;
                }
            }
        }
    }
#pragma unroll
    for (int offset = 0; offset < 64; offset += 32) {
        float vals[32];
#pragma unroll
        for (int j = 0; j < 32; ++j)
            vals[j] = acc[(offset+j)/4][j%4];
        y[(first+(offset+lane)/4)*m+row+lane%4] = reduceScatter<16>(vals,lane);
    }
}

template<int N>
void run(const replay::Product &p,int arm) {
    dim3 grid(4,16,p.m/64);
    switch (arm) {
        case 0: p.launch(); break;
        case 1: product<N,firstMode><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
        case 2: product<N,firstMode+1><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
        case 3: product<N,firstMode+2><<<grid,128>>>(p.w,p.x,p.y,p.m); break;
    }
}
}
