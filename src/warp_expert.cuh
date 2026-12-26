#pragma once
// One lane decodes a subgroup for all 32 lanes in a four-output tile.
// A binary16 scale times a 6-bit scale and 5-bit coefficient needs at
// most 22 significand bits. The product is exact in binary32 in either
// order. Keep the original ordered accumulation for each (row, token).
template <int T, int N, bool Vector> __global__ void warpExpert(const Groups *g, B weights, C x, F y) {
    static_assert((T == Q4K || T == Q5K) && (N == 2048 || N == 512));
    if (blockIdx.y >= g->used)
        return;
    Tile tile = g->list[blockIdx.y];
    constexpr int M = N == 2048 ? 512 : 2048;
    constexpr int blockBytes = T == Q4K ? 144 : 176;
    constexpr int bytes = blockBytes * (N / 256);
    int row = 4 * (blockIdx.x * 4 + threadIdx.x / 32), lane = threadIdx.x % 32;
    int offsets[8];
    float sums[32] = {};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int id = i < tile.size ? g->rows[tile.expert][tile.offset + i] : 0;
        offsets[i] = (N == 512 ? id : id / 8) * N;
    }
    B w = weights + size_t(tile.expert * M + row) * bytes;
#pragma unroll 1
    for (int k = 0; k < N; k += 256, w += blockBytes) {
        uint4 h = *(const uint4 *)(w + (lane / 8) * bytes);
        int shift = 8 * (lane & 3);
        unsigned u = h.y >> shift, v = h.z >> shift, z = h.w >> shift;
        unsigned s = (lane & 4) ? ((z & 15) | ((u >> 2) & 48)) : (u & 63);
        unsigned m = (lane & 4) ? (((z >> 4) & 15) | ((v >> 2) & 48)) : (v & 63);
        float scale = __half2float(__ushort_as_half(h.x & 65535)) * s;
        float bias = __half2float(__ushort_as_half(h.x >> 16)) * m;
        unsigned high[4] = {};
        if constexpr (T == Q5K) {
#pragma unroll
            for (int r = 0; r < 4; r++)
                high[r] = w[r * bytes + 16 + lane];
        }
#pragma unroll
        for (int group = 0; group < 2; group++) {
            [[maybe_unused]] float4 a[8];
            if constexpr (Vector) {
#pragma unroll
                for (int i = 0; i < 8; i++)
                    a[i] = ((const float4 *)x)[(offsets[i] + k) / 4 + group * 32 + lane];
            }
#pragma unroll
            for (int component = 0; component < 4; component++) {
                int j = 4 * group + component;
                float weights4[4];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    unsigned lo = w[bytes * r + (T == Q4K ? 16 : 48) + (j / 2) * 32 + lane];
                    unsigned q = ((lo >> (4 * (j & 1))) & 15) | (((high[r] >> j) & 1) << 4);
                    float d = __shfl_sync(0xffffffff, scale, r * 8 + j);
                    float b = __shfl_sync(0xffffffff, bias, r * 8 + j);
                    weights4[r] = d * int(q) - b;
                }
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float v;
                    if constexpr (Vector)
                        v = component == 0   ? a[i].x
                            : component == 1 ? a[i].y
                            : component == 2 ? a[i].z
                                             : a[i].w;
                    else
                        v = x[offsets[i] + k + j * 32 + lane];
#pragma unroll
                    for (int r = 0; r < 4; r++)
                        sums[i * 4 + r] += v * weights4[r];
                }
            }
        }
    }
    float z = reduceScatter<16>(sums, lane);
    if (lane / 4 < tile.size) {
        int id = g->rows[tile.expert][tile.offset + lane / 4];
        y[id * M + row + lane % 4] = z;
    }
}
template <int T, bool Vector = false>
inline void launchWarpExpert(cudaStream_t s, const Groups *groups, B w, C x, F y, int n, int m, int bytes,
                             bool down, int batch, float4 *tmp = nullptr) {
    if constexpr (Vector) {
        packInputs<<<dim3((n + 511) / 512, down ? batch * 8 : batch), 128, 0, s>>>(x, tmp, n, n);
    }
    C in = Vector ? (C)tmp : x;
    if (down)
        warpExpert<T, 512, Vector><<<dim3(m / 16, batch + 96), 128, 0, s>>>(groups, w, in, y);
    else
        warpExpert<T, 2048, Vector><<<dim3(m / 16, batch + 96), 128, 0, s>>>(groups, w, in, y);
    matrixExpert<T, 8, true, 4, true, 1, true>
        <<<dim3(m / 32, 256), 128, 0, s>>>(groups, w, x, y, n, m, bytes, down);
}
