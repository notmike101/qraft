#pragma once
#include "packed.cuh"
// Exact small-batch Q8 projections. One warp owns R rows with T accumulators
// per row. We stage each FP32 input once in the same lane order as packQ8.
// Dispatch only on aligned shapes, never pad or truncate target positions.
template <int N, int T, int R, int U>
__device__ __forceinline__ void panelRows(B w, const float4 *__restrict__ x, F y, int m, int row) {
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
            bytes[r] = q[r * (N / 4) + j * 32 + lane];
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
    if constexpr (R * T == 32) {
        float all[32];
#pragma unroll
        for (int i = 0; i < 32; i++)
            all[i] = a[i % R][i / R];
        y[lane / R * m + row + lane % R] = reduceScatter<16>(all, lane);
    } else {
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int t = 0; t < T; t++) {
                float sum = warpSum(a[r][t]);
                if (!lane)
                    y[t * m + row + r] = sum;
            }
    }
}
template <int N, int T, int R, int U> __global__ void panelQ8(B w, const float4 *__restrict__ x, F y, int m) {
    panelRows<N, T, R, U>(w, x, y, m, ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R);
}

// The short projections share the input and grid of the primary projection.
// Each output retains its own stride, original weight layout and dot order.
struct JointInputs {
    B main, side, value;
    F out, aux, v;
};
template <int T, int R, int U, bool QSA>
__global__ void jointPanel(JointInputs p, const float4 *__restrict__ x) {
    constexpr int M = QSA ? 8192 : 12288, S = QSA ? 512 : 64;
    static_assert(S % R == 0 && M % R == 0);
    int row = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    bool main = row >= (QSA ? 2 : 1) * S;
    bool value = QSA && row >= S;
    B w = main ? p.main : value ? p.value : p.side;
    F y = main ? p.out : value ? p.v : p.aux;
    int start = main ? (QSA ? 2 : 1) * S : value ? S : 0;
    panelRows<2048, T, R, U>(w, x, y, main ? M : S, row - start);
}

template <bool QSA, int T, int R, int U, int Threads>
inline void launchJoint(cudaStream_t s, JointInputs p, C x, float4 *buf) {
    constexpr int M = QSA ? 9216 : 12352, rows = Threads / 32 * R;
    static_assert(M % rows == 0);
    packInputs<<<dim3(4, T), 128, 0, s>>>(x, buf, 2048, 2048);
    jointPanel<T, R, U, QSA><<<M / rows, Threads, 0, s>>>(p, buf);
}

template <int N, int T, int R, int U, int Threads>
inline void launchPanel(cudaStream_t s, B w, C x, F y, int m, int pitch, float4 *scratch) {
    packInputs<<<dim3((N + 511) / 512, T), 128, 0, s>>>(x, scratch, N, pitch);
    constexpr int rows = Threads / 32 * R;
    panelQ8<N, T, R, U><<<(m + rows - 1) / rows, Threads, 0, s>>>(w, scratch, y, m);
}
// Pick a shape only for projections that improved in both local sweeps.
inline bool panelProjection(cudaStream_t s, B w, C x, F y, int n, int m, int pitch, int b, float4 *buf) {
    if (n == 2048 && (m == 12288 || m == 8192) && b == 3)
        launchPanel<2048, 3, 2, 2, 128>(s, w, x, y, m, pitch, buf);
    else if (n == 2048 && (m == 12288 || m == 8192) && b == 6)
        launchPanel<2048, 6, 2, 2, 128>(s, w, x, y, m, pitch, buf);
    else if (n == 4096 && m == 2048 && b == 3)
        launchPanel<4096, 3, 1, 4, 128>(s, w, x, y, m, pitch, buf);
    else if (n == 4096 && m == 2048 && b == 6)
        launchPanel<4096, 6, 2, 2, 128>(s, w, x, y, m, pitch, buf);
    else if (n == 2048 && m == 12288 && b == 4)
        launchPanel<2048, 4, 2, 2, 128>(s, w, x, y, m, pitch, buf);
    else if (n == 2048 && m == 12288 && b == 8)
        launchPanel<2048, 8, 4, 1, 64>(s, w, x, y, m, pitch, buf);
    else if (n == 4096 && m == 2048 && b == 8)
        launchPanel<4096, 8, 2, 2, 128>(s, w, x, y, m, pitch, buf);
    else if (n == 2048 && m == 8192 && b == 4)
        launchPanel<2048, 4, 2, 1, 64>(s, w, x, y, m, pitch, buf);
    else if (n == 2048 && m == 8192 && b == 8)
        launchPanel<2048, 8, 4, 2, 128>(s, w, x, y, m, pitch, buf);
    else
        return false;
    return true;
}

// These are the exact shapes of Gated DeltaNet and sparse attention
// projections. All inputs are packed with the original 2048-element stride.
template <bool QSA>
inline void projectTogether(cudaStream_t s, JointInputs p, C x, int batch, float4 *buf) {
    require(buf && p.main && p.side && (!QSA || p.value), "joint projection storage");
    if (batch == 8)
        launchJoint<QSA, 8, 4, 1, 64>(s, p, x, buf);
    else if constexpr (QSA) {
        switch (batch) {
            case 2: launchJoint<true, 2, 2, 2, 64>(s, p, x, buf); break;
            case 3: launchJoint<true, 3, 4, 4, 128>(s, p, x, buf); break;
            case 4: launchJoint<true, 4, 2, 2, 64>(s, p, x, buf); break;
            case 6: launchJoint<true, 6, 2, 2, 64>(s, p, x, buf); break;
            default: throw std::runtime_error("unsupported joint attention width");
        }
    } else {
        switch (batch) {
            case 2: launchJoint<false, 2, 2, 4, 128>(s, p, x, buf); break;
            case 3: launchJoint<false, 3, 2, 2, 128>(s, p, x, buf); break;
            case 4: launchJoint<false, 4, 2, 4, 128>(s, p, x, buf); break;
            case 6: launchJoint<false, 6, 2, 4, 128>(s, p, x, buf); break;
            default: throw std::runtime_error("unsupported joint DeltaNet width");
        }
    }
}
