#pragma once
#include "qsa.cuh"
#include "warp_finish.cuh"

// A warp visits K keys in each W-lane group. For W < 32, keep the high
// butterfly levels local, then exchange the remaining partial dots.
// Mode 0 distributes key/query pairs. Mode 1 distributes heads as well.
// Mode 2 is a control with independent reductions for each dot.
template <int W, int K, int T, int Mode, int Stripe = 0>
__global__ void indexPanel(const Input *in, const float *__restrict__ query, Cache c, F scores, int stride,
                           int batch, BlockFilter *clear = nullptr) {
    constexpr int L = 32 / W;
    constexpr int Pairs = K * T;
    static_assert((W == 8 || W == 16 || W == 32) && (Pairs & (Pairs - 1)) == 0);
    if constexpr (T == 1)
        if (clear && blockIdx.x * blockDim.x + threadIdx.x < 512)
            clear->bins[blockIdx.x * blockDim.x + threadIdx.x] = 0;
    int gx = blockIdx.x, gy = blockIdx.y;
    // Give adjacent query groups a chance to share key lines in L2.
    if constexpr (Stripe) {
        int tile = blockIdx.y * gridDim.x + blockIdx.x;
        gx = (tile / (Stripe * gridDim.y)) * Stripe + tile % Stripe;
        gy = (tile / Stripe) % gridDim.y;
    }
    int lane = threadIdx.x % W, first = gy * T;
    int count[T], limit = 0;
    float q[T][4][4][L];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        int n = first + t < batch ? (in[first + t].pos + 1) / 4 : 0;
        count[t] = n > 512 ? n : 0;
        limit = max(limit, count[t]);
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int r = 0; r < L; ++r)
                    q[t][h][i][r] = count[t] ? query[(first + t) * 512 + h * 128 + i * 32 + r * W + lane] : 0;
    }
    int step = (blockDim.x / W) * K;
    int offset = (threadIdx.x % 32) / W;
    int start = gx * step + (threadIdx.x / 32) * L * K;
    for (int base = start; base < limit; base += gridDim.x * step) {
        float key[K][4][L];
#pragma unroll
        for (int j = 0; j < K; ++j) {
            int pos = min(base + j * L + offset, limit - 1);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int r = 0; r < L; ++r)
                    key[j][i][r] = __half2float(c.index[pos * 128 + i * 32 + r * W + lane]);
        }
        float dots[4][Pairs];
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int j = 0; j < K; ++j) {
                    float z[L] = {};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int r = 0; r < L; ++r)
                            z[r] += q[t][h][i][r] * key[j][i][r];
#pragma unroll
                    for (int d = L / 2; d; d /= 2)
#pragma unroll
                        for (int r = 0; r < d; ++r)
                            z[r] += z[r + d];
                    dots[h][t * K + j] = z[0];
                }
        if constexpr (Mode == 2) {
#pragma unroll
            for (int p = 0; p < Pairs; ++p) {
                float s = 0;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float z = finishTile<1, W / 2>(&dots[h][p], lane);
                    s += fmaxf(0, z);
                }
                int pos = base + offset + (p % K) * L;
                if (!lane && pos < count[p / K])
                    scores[(first + p / K) * stride + pos] = s * rsqrtf(128.f);
            }
        } else {
            float s = 0;
            if constexpr (Mode == 0) {
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    s += fmaxf(0, finishTile<Pairs, W / 2>(dots[h], lane));
            } else {
                float all[4 * Pairs];
#pragma unroll
                for (int p = 0; p < Pairs; ++p)
#pragma unroll
                    for (int h = 0; h < 4; ++h)
                        all[p * 4 + h] = dots[h][p];
                float z = fmaxf(0, finishTile<4 * Pairs, W / 2>(all, lane));
                s = z;
#pragma unroll
                for (int h = 1; h < 4; ++h)
                    s += __shfl_xor_sync(~0u, z, h * (W / (4 * Pairs)));
            }
            constexpr int D = W / Pairs;
            int j = base + offset + ((lane / D) % K) * L;
            int t = lane / (D * K);
#pragma unroll
            for (int i = 0; i < T; ++i)
                if (lane % D == 0 && t == i && j < count[i])
                    scores[(first + i) * stride + j] = s * rsqrtf(128.f);
        }
    }
}
