#pragma once
// Batched HC verification. One block owns a complete residual branch.
// Keep the serial sum and the same 256-thread reduction used by norm.
__global__ void blockInjectNorm(F res, C value, C low, C weight, F normalized) {
    int t = blockIdx.y, c = blockIdx.x, l = threadIdx.x;
    float gain = 2.f * sig(.25f * low[t * 260 + 256 + c]);
    float v[8], ss = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = l + i * 256;
        int dst = t * 8192 + c * 2048 + j;
        v[i] = res[dst] + value[t * 2048 + j] * gain;
        res[dst] = v[i];
        ss += v[i] * v[i];
    }
    float scale = rsqrtf(reduce(ss) / 2048 + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = c * 2048 + i * 256 + l;
        normalized[t * 8192 + j] = v[i] * scale * weight[j];
    }
}
// Consume the four residual branches for eight positions in a warp. The
// final reduction assigns one gate to each lane. Keep branches in order.
// For narrower batches use independent channel groups to fill the warp.
template <int T, bool Pack = false, int Active = T> __global__ void blockMix(B w, C low, C normalized, F out, F packed = nullptr) {
    static_assert(Active > 0 && Active <= T);
    constexpr int R = 32 / T, Channels = R / 4;
    int lane = threadIdx.x & 31;
    int first = (blockIdx.x * 4 + threadIdx.x / 32) * Channels;
    float sums[32] = {};
#pragma unroll
    for (int k = 0; k < 2; k++) {
        char4 q[R];
        uint2 scale[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            int row = first + r / 4 + 2048 * (r % 4);
            q[r] = ((const char4 *)w)[64 * row + 32 * k + lane];
            scale[r] = ((const uint2 *)(w + 8192 * 256))[2 * row + k];
        }
#pragma unroll
        for (int t = 0; t < Active; t++) {
            C x = low + t * 260 + k * 128 + lane;
#pragma unroll
            for (int r = 0; r < R; r++) {
                uint2 d = scale[r];
                auto v = q[r];
                float &z = sums[t * R + r];
                z += x[0] * __half2float(__ushort_as_half(d.x & 65535)) * v.x;
                z += x[32] * __half2float(__ushort_as_half(d.x >> 16)) * v.y;
                z += x[64] * __half2float(__ushort_as_half(d.y & 65535)) * v.z;
                z += x[96] * __half2float(__ushort_as_half(d.y >> 16)) * v.w;
            }
        }
    }
    float gate = sig(reduceScatter<16>(sums, lane));
    int t = lane / R, col = first + (lane % R) / 4;
    float a = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        float g = __shfl_sync(0xffffffff, gate, c, 4);
        // Inactive groups still participate in the warp shuffle. No inactive
        // row is consumed, written or exposed to a following projection.
        if (t < Active)
            a += normalized[t * 8192 + c * 2048 + col] * g;
    }
    if (!(lane & 3) && t < Active) {
        out[t * 2048 + col] = a * .25f;
        if constexpr (Pack)
            packed[t * 2048 + (col & ~127) + (col & 31) * 4 + ((col & 127) >> 5)] = a * .25f;
    }
}

__global__ void injectPack(F res, C value, C low, C weight, F normalized, float4 *vec) {
    int t = blockIdx.y, c = blockIdx.x, l = threadIdx.x;
    int off = t * 8192 + c * 2048;
    float gain = 2.f * sig(.25f * low[t * 260 + 256 + c]);
    float v[8], ss = 0;
    __shared__ float tile[2048];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = l + i * 256;
        v[i] = res[off + j] + value[t * 2048 + j] * gain;
        res[off + j] = v[i];
        ss += v[i] * v[i];
    }
    float scale = rsqrtf(reduce(ss) / 2048 + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = l + i * 256;
        tile[j] = normalized[off + j] = v[i] * scale * weight[c * 2048 + j];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int p = l + 256 * i, j = p / 32 * 128 + p % 32;
        vec[off / 4 + p] = make_float4(tile[j], tile[j + 32], tile[j + 64], tile[j + 96]);
    }
}

template <int U, int T, int Group = 1, int Stripe = 0> __global__ void downVector(B w, const float4 *x, F low) {
    int group = blockIdx.x, token = blockIdx.y;
    // Neighboring warps can reuse a row in L1. The stripe variant
    // rotates the grid at CTA granularity to encourage L2 reuse.
    if constexpr (Stripe) {
        int index=blockIdx.y*gridDim.x+blockIdx.x;
        group=index/(Stripe*gridDim.y)*Stripe+index%Stripe;
        token=index/Stripe%gridDim.y;
    }
    int warp = (group * blockDim.x + threadIdx.x) / 32, l = threadIdx.x & 31;
    int row = warp / Group;
    token = (token * Group + warp % Group) * T;
    if (row >= 260)
        return;
    const char4 *q = (const char4 *)(w + row * 8192);
    const uint2 *d = (const uint2 *)(w + 260 * 8192) + row * 64;
    float sum[T] = {};
#pragma unroll U
    for (int i = 0; i < 64; i++) {
        char4 z = q[i * 32 + l];
        uint2 u = d[i];
#pragma unroll
        for (int t = 0; t < T; t++) {
            float4 a = x[(token + t) * 2048 + i * 32 + l];
            sum[t] += a.x * __half2float(__ushort_as_half(u.x & 65535)) * z.x;
            sum[t] += a.y * __half2float(__ushort_as_half(u.x >> 16)) * z.y;
            sum[t] += a.z * __half2float(__ushort_as_half(u.y & 65535)) * z.z;
            sum[t] += a.w * __half2float(__ushort_as_half(u.y >> 16)) * z.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float r = warpSum(sum[t]);
        if (!l)
            low[(token + t) * 260 + row] = row < 256 ? silu(r * .25f) : r;
    }
}
