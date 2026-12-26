#pragma once
// Multi-position verifier projections. Transpose the activations once per
// matrix, then broadcast the same Q8 quants and scales across target rows.
// N is the reduction dimension. Warp order and rounding match packedDot.
template <int N, int T, int U = 4> __global__ void verifyMatrix(B w, const float4 *x, F out, int m) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (row >= m)
        return;
    const char4 *q = (const char4 *)(w + row * N);
    const uint2 *scales = (const uint2 *)(w + m * N) + row * (N / 128);
    float acc[T] = {};
#pragma unroll U
    for (int j = 0; j < N / 128; j++) {
        char4 v = q[j * 32 + lane];
        uint2 d = scales[j];
        float a = __half2float(__ushort_as_half(d.x & 65535));
        float b = __half2float(__ushort_as_half(d.x >> 16));
        float c = __half2float(__ushort_as_half(d.y & 65535));
        float e = __half2float(__ushort_as_half(d.y >> 16));
#pragma unroll
        for (int t = 0; t < T; t++) {
            float4 f = x[t * (N / 4) + j * 32 + lane];
            acc[t] += f.x * a * v.x;
            acc[t] += f.y * b * v.y;
            acc[t] += f.z * c * v.z;
            acc[t] += f.w * e * v.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float z = warpSum(acc[t]);
        if (!lane)
            out[t * m + row] = z;
    }
}

template <int N, int T>
inline void launchVerifier(cudaStream_t s, B w, C x, F y, int m, int pitch, float4 *scratch) {
    packInputs<<<dim3((N + 511) / 512, T), 128, 0, s>>>(x, scratch, N, pitch);
    verifyMatrix<N, T><<<(m + 3) / 4, 128, 0, s>>>(w, scratch, y, m);
}
inline bool verifyProjection(cudaStream_t s, B w, C x, F y, int n, int m, int pitch, int b, float4 *scratch) {
    if (n == 8192 && (m == 260 || m == 256)) {
        launchPacked<1, 1>(s, w, x, y, n, m, pitch, b);
    } else if (n == 256 && m == 8192 && b >= 4) {
        launchPacked<4, 8, true>(s, w, x, y, n, m, pitch, b);
    } else if (n == 2048 && m == 12288 && b == 2) {
        launchPacked<2, 2>(s, w, x, y, n, m, pitch, b);
    } else if (n == 2048 && m == 12288 && b == 4) {
        launchVerifier<2048, 4>(s, w, x, y, m, pitch, scratch);
    } else if (n == 2048 && m == 12288 && b == 8) {
        launchPacked<4, 8, true>(s, w, x, y, n, m, pitch, b);
    } else if (n == 4096 && m == 2048 && b == 4) {
        launchVerifier<4096, 4>(s, w, x, y, m, pitch, scratch);
    } else if (n == 4096 && m == 2048 && b == 8) {
        launchVerifier<4096, 8>(s, w, x, y, m, pitch, scratch);
    } else
        return false;
    return true;
}
