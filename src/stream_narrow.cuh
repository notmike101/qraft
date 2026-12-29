#pragma once
#include "subwarp_q8.cuh"

namespace stream_narrow {
// Keep the load experiment outside the control kernels. Factoring either
// production inner loop changed its SM86 instruction fingerprint.
// These width-specific paths mirror panel.cuh and subwarp_q8.cuh.
// The verifier uses policy 2. Other policies are only timing controls.
template<int Policy, class Word>
__device__ __forceinline__ Word projectionCode(const Word *p) {
    static_assert(sizeof(Word)==4 && Policy>=0 && Policy<=3);
    if constexpr (Policy==0) return *p;
    else if constexpr (Policy==1) return __ldcg(p);
    else if constexpr (Policy==2) return __ldcs(p);
    else {
        unsigned bits;
        asm("ld.global.L1::no_allocate.b32 %0, [%1];" : "=r"(bits) : "l"(p));
        Word value;
        memcpy(&value,&bits,sizeof(bits));
        return value;
    }
}

template <int N, int T, int R, int U, int Finish=0, int Policy=0>
__device__ __forceinline__ void streamRows(B w, const float4 *__restrict__ x, F y, int m, int row) {
    static_assert(T==2 && R==2 && U==2);
    if (row >= m)
        return;
    const int lane = threadIdx.x & 31;
    const char4 *q = reinterpret_cast<const char4 *>(w + row * N);
    const uint2 *scales = reinterpret_cast<const uint2 *>(w + m * N) + row * (N / 128);
    float a[R][T] = {};
#pragma unroll U
    for (int j = 0; j < N / 128; j++) {
        char4 bytes[R];
        uint2 d[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            bytes[r] = projectionCode<Policy>(q + r * (N / 4) + j * 32 + lane);
            d[r] = scales[r * (N / 128) + j];
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            float4 v = x[t * (N / 4) + j * 32 + lane];
#pragma unroll
            for (int r = 0; r < R; r++) {
                auto s = d[r];
                auto z = bytes[r];
                a[r][t] += v.x * __half2float(__ushort_as_half(s.x & 65535)) * z.x;
                a[r][t] += v.y * __half2float(__ushort_as_half(s.x >> 16)) * z.y;
                a[r][t] += v.z * __half2float(__ushort_as_half(s.y & 65535)) * z.z;
                a[r][t] += v.w * __half2float(__ushort_as_half(s.y >> 16)) * z.w;
            }
        }
    }
    if constexpr (Finish)
        finishPanel<R,T,0,2>(a,y,m,row,lane);
    else {
#pragma unroll
        for (int r=0; r<R; r++)
#pragma unroll
            for (int t=0; t<T; t++) {
                float sum=warpSum(a[r][t]);
                if (!lane) y[t*m+row+r]=sum;
            }
    }
}
template <int T, int R, int U, bool QSA, int Finish, int Policy>
__device__ __forceinline__ void jointRows(JointInputs p, const float4 *__restrict__ x) {
    constexpr int M = QSA ? 8192 : 12288, S = QSA ? 512 : 64;
    static_assert(S % R == 0 && M % R == 0);
    int row = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    bool main = row >= (QSA ? 2 : 1) * S;
    bool value = QSA && row >= S;
    B w = main ? p.main : value ? p.value : p.side;
    F y = main ? p.out : value ? p.v : p.aux;
    int start = main ? (QSA ? 2 : 1) * S : value ? S : 0;
    streamRows<2048,T,R,U,Finish,Policy>(w,x,y,main?M:S,row-start);
}
template<int T, int R, int U, bool Broadcast, bool Bias, bool Attention, int Policy>
__device__ __forceinline__ void narrowRows(B main, B beta, C x, F y, B vWeight, F second, F last) {
    constexpr int mainRows = Attention ? 8192 : 12288, betaRows = Attention ? 512 : 64, cols = 2048;
    int lane = threadIdx.x & 31;
    int first = R * ((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    bool third = Attention && first >= mainRows + betaRows;
    int row = first < mainRows ? first : first - mainRows - (third ? betaRows : 0);
    int stride = first < mainRows ? mainRows : betaRows;
    B w = first < mainRows ? main : third ? vWeight : beta;
    if (first >= mainRows)
        y = third ? last : second ? second : y + mainRows*T;
    auto q = reinterpret_cast<const unsigned *>(w) + row * (cols / 4);
    auto scales = reinterpret_cast<const uint2 *>(w + cols * stride) + row * 16;
    [[maybe_unused]] unsigned words[R];
    if constexpr (Broadcast) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            words[r] = reinterpret_cast<const unsigned *>(scales + r * 16)[lane];
    }
    float acc[R*T] = {};
#pragma unroll U
    for (int k = 0; k < 16; ++k) {
        unsigned codes[R];
        uint2 d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            codes[r] = projectionCode<Policy>(q + r * (cols / 4) + k * 32 + lane);
            if constexpr (Broadcast) {
                d[r].x = __shfl_sync(0xffffffff, words[r], 2*k);
                d[r].y = __shfl_sync(0xffffffff, words[r], 2*k+1);
            } else
                d[r] = scales[r * 16 + k];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float4 v;
            if constexpr (T == 1) {
                C a = x + k*128 + lane;
                v = make_float4(a[0],a[32],a[64],a[96]);
            } else
                v = reinterpret_cast<const float4 *>(x)[t*512+k*32+lane];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float &z = acc[t*R+r];
                z += v.x * __half2float(__ushort_as_half(d[r].x & 65535)) * expandQ8<0,Bias>(codes[r]);
                z += v.y * __half2float(__ushort_as_half(d[r].x >> 16)) * expandQ8<1,Bias>(codes[r]);
                z += v.z * __half2float(__ushort_as_half(d[r].y & 65535)) * expandQ8<2,Bias>(codes[r]);
                z += v.w * __half2float(__ushort_as_half(d[r].y >> 16)) * expandQ8<3,Bias>(codes[r]);
            }
        }
    }
    float z = finishTile<R*T>(acc,lane);
    constexpr int step = 32 / (R*T);
    if (lane % step == 0)
        y[(lane/step/R)*stride + row + (lane/step)%R] = z;
}

template<int Policy>
__global__ void streamGdn(B main, B beta, C x, F y, B vWeight, F second, F last) {
    narrowRows<1,2,4,true,true,false,Policy>(main,beta,x,y,vWeight,second,last);
}
template<int Policy, bool QSA>
__global__ void streamPair(JointInputs p, const float4 *__restrict__ x) {
    jointRows<2,2,2,QSA,QSA?0:1,Policy>(p,x);
}
} // namespace stream_narrow
