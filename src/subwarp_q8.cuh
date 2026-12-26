#pragma once
#include "panel.cuh"
#include "static_q8.cuh"

// Split one 32-lane dot into two or four adjacent features per thread.
// Keep a separate FP32 chain per original lane. The cross-thread steps
// perform the high XOR distances, then the final low distances stay local.
template<bool Attention, int T, int V, int U, bool Broadcast, bool Bias>
__global__ void subwarpInput(JointInputs p, C x) {
    static_assert((V == 2 || V == 4) && (T == 1 || T == 2));
    constexpr int group = 32 / V, mainRows = Attention ? 8192 : 12288, extra = Attention ? 512 : 64;
    int index = (blockIdx.x * blockDim.x + threadIdx.x) / group;
    int lane = threadIdx.x % group;
    bool main = index < mainRows;
    bool value = Attention && index >= mainRows + extra;
    int row = main ? index : index - mainRows - (value ? extra : 0);
    int stride = main ? mainRows : extra;
    B w = main ? p.main : value ? p.value : p.side;
    F out = main ? p.out : value ? p.v : p.aux;
    const uint2 *scales = reinterpret_cast<const uint2 *>(w + stride * 2048) + row * 16;
    using Codes = std::conditional_t<V == 2, uint2, uint4>;
    using Values = std::conditional_t<V == 2, float2, float4>;
    const Codes *bytes = reinterpret_cast<const Codes *>(w + row * 2048) + lane;
    [[maybe_unused]] uint2 local[V/2];
    if constexpr (Broadcast) {
#pragma unroll
        for (int i = 0; i < V/2; ++i)
            local[i] = scales[lane + i * group];
    }
    float sums[T][V] = {};
#pragma unroll U
    for (int k = 0; k < 16; ++k) {
        Codes z = bytes[k * group];
        unsigned words[V];
        words[0] = z.x;
        words[1] = z.y;
        if constexpr (V == 4) {
            words[2] = z.z;
            words[3] = z.w;
        }
        uint2 d;
        if constexpr (Broadcast) {
            auto s = local[0];
            if constexpr (V == 4)
                s = k < group ? local[0] : local[1];
            d.x = __shfl_sync(0xffffffff, s.x, k % group, group);
            d.y = __shfl_sync(0xffffffff, s.y, k % group, group);
        } else
            d = scales[k];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            unsigned bits = (f < 2 ? d.x : d.y) >> (16 * (f % 2));
            float scale = __half2float(__ushort_as_half(bits & 65535));
            float codes[V];
#pragma unroll
            for (int j = 0; j < V; ++j)
                codes[j] = f == 0 ? expandQ8<0,Bias>(words[j]) : f == 1 ? expandQ8<1,Bias>(words[j]) :
                           f == 2 ? expandQ8<2,Bias>(words[j]) : expandQ8<3,Bias>(words[j]);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                auto v = reinterpret_cast<const Values *>(x + t*2048 + k*128 + f*32)[lane];
                sums[t][0] += v.x * scale * codes[0];
                sums[t][1] += v.y * scale * codes[1];
                if constexpr (V == 4) {
                    sums[t][2] += v.z * scale * codes[2];
                    sums[t][3] += v.w * scale * codes[3];
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int delta = group/2; delta; delta /= 2) {
#pragma unroll
            for (int j = 0; j < V; ++j)
                sums[t][j] += __shfl_xor_sync(0xffffffff, sums[t][j], delta, group);
        }
        if (lane == 0) {
            if constexpr (V == 4) {
                sums[t][0] += sums[t][2];
                sums[t][1] += sums[t][3];
            }
            out[row + t*stride] = sums[t][0] + sums[t][1];
        }
    }
}

// Each warp reads 16 groups of four FP16 scales per output row. Broadcast
// variants load all 64 scales as one word per lane and use warp shuffles to
// select the group. The existing kernels issue uniform uint2 loads.
template<int T, int R, int U, bool Broadcast, bool Bias, bool Attention = false>
__global__ void narrowInput(B main, B beta, C x, F y, B vWeight = nullptr, F second = nullptr, F last = nullptr) {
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
            codes[r] = q[r * (cols / 4) + k * 32 + lane];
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
