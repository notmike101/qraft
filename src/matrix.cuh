#pragma once
// Each warp owns an R x T rectangle of output. The reduction axis is
// distributed identically to dot<Q8>. All accumulators use the same FMA
// order as single-row decode, including the x * scale rounding point.
template <int R, int T, bool Full>
__global__ void matrixQ8(B weights, C x, F y, int n, int m, int pitch, int batch) {
    int l = threadIdx.x & 31;
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * R;
    int first = blockIdx.y * T;
    if (row >= m)
        return;
    int bytes = n / 32 * 34;
    B w = weights + row * bytes;
    float acc[R][T] = {};
#pragma unroll 2
    for (int j = 0; j < n; j += 32, w += 34) {
        float v[T];
#pragma unroll
        for (int i = 0; i < T; i++)
            v[i] = (Full || first + i < batch) ? x[(first + i) * pitch + j + l] : 0.f;
#pragma unroll
        for (int r = 0; r < R; r++) {
            B p = w + r * bytes;
            float d = hf(p), q = float(((const signed char *)p)[2 + l]);
#pragma unroll
            for (int i = 0; i < T; i++)
                acc[r][i] += v[i] * d * q;
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int i = 0; i < T; i++) {
            float z = warpSum(acc[r][i]);
            if (!l && (Full || first + i < batch))
                y[(first + i) * m + row + r] = z;
        }
    }
}

template <int R, int T>
inline void launchMatrix(cudaStream_t s, B weights, C x, F y, int n, int m, int pitch, int b) {
    dim3 grid((m + 4 * R - 1) / (4 * R), (b + T - 1) / T);
    if (b % T)
        matrixQ8<R, T, false><<<grid, 128, 0, s>>>(weights, x, y, n, m, pitch, b);
    else
        matrixQ8<R, T, true><<<grid, 128, 0, s>>>(weights, x, y, n, m, pitch, b);
}
