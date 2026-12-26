#pragma once
// Included in the proposal namespace. One warp handles a group of queries
// for the same KV head. Each lane still accumulates four key dimensions.
template <int Heads, int Warps> __global__ void groupDots(C q, C k, C history, F out, const int2 *args) {
    static_assert(8 % Heads == 0);
    int first = blockIdx.y * Heads, t = first / 16, h = (first % 16) / 8, lane = threadIdx.x % 32;
    int start = args->y + t + 1, n = 2047 - t;
    float query[Heads][4];
#pragma unroll
    for (int r = 0; r < Heads; r++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            query[r][j] = q[(first + r) * 128 + j * 32 + lane];
#pragma unroll 2
    for (int i = blockIdx.x * Warps + threadIdx.x / 32; i < n + 8; i += gridDim.x * Warps) {
        C key = (i < n ? history + (start + i) * 256 : k + (i - n) * 256) + h * 128;
        float v[Heads] = {};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float a = key[j * 32 + lane];
#pragma unroll
            for (int r = 0; r < Heads; r++)
                v[r] += a * query[r][j];
        }
#pragma unroll
        for (int r = 0; r < Heads; r++) {
            float s = warpSum(v[r]) * .0883883476483f;
            if (!lane)
                out[(first + r) * 2056 + i] = s;
        }
    }
}

// Score 2055 is always padding. Save the reciprocal there, keeping it
// separate from the unnormalized weights to preserve the final rounding.
__global__ void normalizeWindow(F raw, const int2 *args) {
    int task = blockIdx.x, i = threadIdx.x, end = 2055 - task / 16;
    F row = raw + task * 2056;
    float top = -INFINITY;
    for (int a = i; a < end; a += 256)
        top = fmaxf(top, row[a]);
    for (int k = 16; k; k /= 2)
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, k));
    __shared__ float peaks[8];
    if (!(i % 32))
        peaks[i / 32] = top;
    __syncthreads();
    top = peaks[i % 8];
    for (int k = 4; k; k /= 2)
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, k));
    float total = 0;
    for (int a = i; a < end; a += 256)
        total += (row[a] = expf(row[a] - top));
    float inv = 1.f / reduce(total);
    if (!i)
        row[2055] = inv;
}

template <int Heads, int Cols, int Unroll>
__global__ void stripeValues(C raw, C v, C history, F out, const int2 *args) {
    static_assert(8 % Heads == 0 && 128 % Cols == 0 && Cols % 32 == 0);
    int first = blockIdx.y * Heads, t = first / 16, h = (first % 16) / 8;
    int i = threadIdx.x, j = blockIdx.x * Cols + i % Cols;
    int start = args->y + t + 1, n = 2047 - t;
    C base = history + start * 256 + h * 128 + j;
    C scores = raw + first * 2056;
    float acc[Heads] = {};
    int p = i / Cols;
    for (; p < 1984; p += 2 * Unroll) {
#pragma unroll
        for (int u = 0; u < Unroll; u++) {
            float val = base[(p + 2 * u) * 256];
#pragma unroll
            for (int r = 0; r < Heads; r++)
                acc[r] += val * scores[r * 2056 + p + 2 * u];
        }
    }
    for (; p < n + 8; p += 2) {
        float val = p < n ? base[p * 256] : v[(p - n) * 256 + h * 128 + j];
#pragma unroll
        for (int r = 0; r < Heads; r++)
            acc[r] += val * scores[r * 2056 + p];
    }
    __shared__ float partial[Heads][Cols];
    if (i >= Cols) {
#pragma unroll
        for (int r = 0; r < Heads; r++)
            partial[r][i - Cols] = acc[r];
    }
    __syncthreads();
    if (i < Cols) {
#pragma unroll
        for (int r = 0; r < Heads; r++)
            out[(first + r) * 128 + j] = (acc[r] + partial[r][i]) * scores[r * 2056 + 2055];
    }
}
