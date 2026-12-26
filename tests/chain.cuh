#pragma once
// Compare shorter serialized FMA chains with the exact same reduction.
// A warp owns 1/Stages of one row. Each warp prepares its scaled inputs
// independently and uses the previous warp's exact FP32 accumulator.
template <int Stages, bool Async>
__global__ __launch_bounds__(Stages * 128) void chainDown(B down, C res, C val, C prev, C scale, F next,
                                                          F normalized, F low) {
    constexpr int Width = 8 / Stages, N = 64 / Stages;
    static_assert(Stages == 2 || Stages == 4);
    extern __shared__ uint4 area[];
    F y = (F)area;
    int i = threadIdx.x, team = i * Width / 256, t = (i * Width) & 255, lane = i & 31;
    int warp = i / 32, stage = warp / 4, row = blockIdx.x * 4 + warp % 4;
    __shared__ float part[4][8], pass[4][32];
    auto srcQ = (const uint4 *)(down + blockIdx.x * 32768);
    auto srcD = (const uint4 *)(down + 260 * 8192 + blockIdx.x * 2048);
    if constexpr (Async) {
#pragma unroll
        for (int j = 0; j < 2048; j += Stages * 128)
            __pipeline_memcpy_async(area + 2048 + i + j, srcQ + i + j, 16);
        if (i < 128)
            __pipeline_memcpy_async(area + 4096 + i, srcD + i, 16);
        __pipeline_commit();
    }
    char4 q[N];
    uint2 d[N];
    int base = warp % 4 * 64 + stage * N;
    if constexpr (!Async) {
#pragma unroll
        for (int j = 0; j < N; j++) {
            q[j] = ((const char4 *)srcQ)[(base + j) * 32 + lane];
            d[j] = ((const uint2 *)srcD)[base + j];
        }
    }
    {
        struct alignas(Width * 4) Pack {
            float item[Width];
        };
        Pack v[8], weights[8];
        float gate = 2.f * sig(.25f * prev[256 + team]);
        float sum[Width] = {};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = team * 2048 + t + k * 256;
            weights[k] = *(const Pack *)(scale + j);
            Pack x = *(const Pack *)(res + j), value = *(const Pack *)(val + t + k * 256);
#pragma unroll
            for (int r = 0; r < Width; r++) {
                v[k].item[r] = x.item[r] + value.item[r] * gate;
                sum[r] += v[k].item[r] * v[k].item[r];
            }
        }
        // Keep the original XOR butterfly. Its low bits now select registers.
#pragma unroll
        for (int d = 16 / Width; d; d /= 2) {
#pragma unroll
            for (int r = 0; r < Width; r++)
                sum[r] += __shfl_xor_sync(0xffffffff, sum[r], d, 32 / Width);
        }
#pragma unroll
        for (int d = Width / 2; d; d /= 2) {
#pragma unroll
            for (int r = 0; r < d; r++)
                sum[r] += sum[r + d];
        }
        if (!(t & 31))
            part[team][t / 32] = sum[0];
        __syncthreads();
        float inv = rsqrtf(warpSum(lane < 8 ? part[team][lane] : 0.f) / 2048 + 1e-6f);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = team * 2048 + t + k * 256;
            Pack z;
#pragma unroll
            for (int r = 0; r < Width; r++)
                z.item[r] = v[k].item[r] * inv * weights[k].item[r];
            *(Pack *)(y + j) = z;
            if (blockIdx.x == team) {
                *(Pack *)(next + j) = v[k];
                *(Pack *)(normalized + j) = z;
            }
        }
    }
    if constexpr (Async)
        __pipeline_wait_prior(0);
    __syncthreads();
    float scaled[4 * N];
#pragma unroll
    for (int j = 0; j < N; j++) {
        if constexpr (Async) {
            q[j] = ((const char4 *)(area + 2048))[(base + j) * 32 + lane];
            d[j] = ((const uint2 *)(area + 4096))[base + j];
        }
#pragma unroll
        for (int f = 0; f < 4; f++) {
            unsigned u = (f < 2 ? d[j].x : d[j].y) >> (16 * (f % 2));
            scaled[j * 4 + f] =
                __fmul_rn(y[(stage * N + j) * 128 + 32 * f + lane], __half2float(__ushort_as_half(u & 65535)));
        }
    }
    float z = 0;
#pragma unroll
    for (int h = 0; h < Stages; h++) {
        if (stage == h) {
            if (h)
                z = pass[warp % 4][lane];
#pragma unroll
            for (int j = 0; j < N; j++) {
                z = __fmaf_rn(scaled[j * 4], float(q[j].x), z);
                z = __fmaf_rn(scaled[j * 4 + 1], float(q[j].y), z);
                z = __fmaf_rn(scaled[j * 4 + 2], float(q[j].z), z);
                z = __fmaf_rn(scaled[j * 4 + 3], float(q[j].w), z);
            }
            if (h + 1 < Stages)
                pass[warp % 4][lane] = z;
        }
        if (h + 1 < Stages)
            __syncthreads();
    }
    if (stage == Stages - 1) {
        z = warpSum(z);
        if (!lane)
            low[row] = row < 256 ? silu(z * .25f) : z;
    }
}