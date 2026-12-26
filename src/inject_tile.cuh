#pragma once
// Verification only. One CTA owns one branch and token. The shared
// transpose and warp partials become visible at the same barrier.
template<bool Short, bool Early, bool VecFirst>
__global__ void injectTile(F res, C value, C low, C weight, F normalized, float4 *vec) {
    const int t = blockIdx.y, c = blockIdx.x, l = threadIdx.x;
    const int off = t * 8192 + c * 2048;
    const float gain = 2.f * sig(.25f * low[t * 260 + 256 + c]);
    __shared__ float tile[2048], warp[8];
    const int base = (l / 32) * 128 + (l & 31);
    float weights[8], ss = 0;
    if constexpr (Early) {
#pragma unroll
        for (int i = 0; i < 8; i++)
            weights[i] = weight[c * 2048 + base + (i / 4) * 1024 + (i % 4) * 32];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int j = l + i * 256;
        const float v = res[off + j] + value[t * 2048 + j] * gain;
        tile[j] = v;
        res[off + j] = v;
        ss += v * v;
    }
    ss = warpSum(ss);
    if (!(l & 31))
        warp[l / 32] = ss;
    __syncthreads();
    // Squared norms are nonnegative. The first two XOR stages of
    // the zero-padded reduction only add zero to the eight partials.
    if constexpr (Short) {
        ss = warp[l & 7];
#pragma unroll
        for (int k = 4; k; k /= 2)
            ss += __shfl_xor_sync(0xffffffff, ss, k);
    } else
        ss = warpSum((l & 31) < 8 ? warp[l & 31] : 0.f);
    const float scale = rsqrtf(ss / 2048 + 1e-6f);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int j = base + i * 1024;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float w = Early ? weights[4*i+k] : weight[c * 2048 + j + k * 32];
            v[k] = tile[j + k * 32] * scale * w;
            if constexpr (!VecFirst)
                normalized[off + j + k * 32] = v[k];
        }
        vec[off / 4 + l + 256 * i] = make_float4(v[0], v[1], v[2], v[3]);
        if constexpr (VecFirst) {
#pragma unroll
            for (int k = 0; k < 4; k++)
                normalized[off + j + k * 32] = v[k];
        }
    }
}
