#pragma once
// Included inside proposal. Only finite, nonnegative partial sums enter
// this reduction. Elide additions of zero above the last active warp,
// retaining the original descending XOR order (including signed zero inputs).
template<int Warps>
__device__ inline float sumSquares(float sum) {
    __shared__ float partial[Warps];
    const int lane = threadIdx.x;
    sum = warpSum(sum);
    if (!(lane & 31))
        partial[lane / 32] = sum;
    __syncthreads();
    sum = partial[lane % Warps];
#pragma unroll
    for (int i = Warps / 2; i; i /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, i);
    return sum;
}

// Single-use live RMS. Keep the eight FP32 elements in each lane through
// normalization. When joining the preceding residual, write normalized
// values to a DIFFERENT plane: the next token still reads the old y.
template<bool Residual>
__global__ void joinedRms(F x, C in, C change, const bf *base, const bf *weight, F dst, bf *packed) {
    const int t = blockIdx.x;
    float values[8], weights[8], sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = i * 256 + threadIdx.x;
        int k = t * D + j;
        float value = x[k];
        if constexpr (Residual) {
            int d = t * 512 + 256 + j / 16;
            // Keep the original multiply rounded before the optional second tap.
            float delta = __fmul_rn(__bfloat162float(base[4096+j]) + change[d], in[k]);
            if (t)
                delta += (__bfloat162float(base[4096+D+j]) + change[d+128]) * in[k-D];
            value = __fadd_rn(value, delta);
            x[k] = value;
        }
        weights[i] = __bfloat162float(weight[j]);
        values[i] = value;
        sum += value * value;
    }
    float inv = rsqrtf(sumSquares<8>(sum) / D + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = t * D + i * 256 + threadIdx.x;
        float value = values[i] * inv * weights[i];
        dst[k] = value;
        packed[k] = __float2bfloat16(value);
    }
}

// Each 128-lane block owns a whole head. The first 64 lanes read both
// halves before writing. Only the accepted path writes to persistent KV.
// Its launch covers exactly two heads per committed position.
template<bool Publish>
__global__ void joinedRotate(F x, const bf *weight, int pos, int heads, const int2 *args,
                             C value, F keys, F values) {
    __shared__ float norm[128];
    const int j = threadIdx.x, i = blockIdx.x * 128 + j;
    int offset = args->y;
    float v = x[i];
    int at = i;
    if constexpr (Publish) {
        at += (2048 + offset) * 256;
        values[at] = value[i];
    }
    float inv = rsqrtf(sumSquares<4>(v*v) / 128 + 1e-6f);
    norm[j] = v * inv * __bfloat162float(weight[j]);
    __syncthreads();
    if (j < 64) {
        float s, c;
        sincosf((pos + offset + blockIdx.x / heads) * powf(1e7f, -float(j) / 64), &s, &c);
        float a = norm[j], b = norm[j+64];
        F out = Publish ? keys : x;
        out[at] = a * c - b * s;
        out[at+64] = a * s + b * c;
    }
}
