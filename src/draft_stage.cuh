#pragma once
// Inside proposal. These kernels keep the same FP32 expressions as rms, conv,
// gate and rotate. Only the conversion that already precedes linear is moved.
__global__ void stagedRms(C x, const bf *w, F y, bf *packed) {
    int base = blockIdx.x * D;
    float sum = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        sum += x[base + i] * x[base + i];
    float inv = rsqrtf(reduce(sum) / D + 1e-6f);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float value = x[base + i] * inv * __bfloat162float(w[i]);
        y[base + i] = value;
        packed[base + i] = __float2bfloat16(value);
    }
}

__global__ void stagedConv(C in, C change, const bf *base, bf *packed) {
    int i = blockIdx.x * 256 + threadIdx.x, t = i / D, j = i % D;
    int d = t * 512 + j / 16;
    float y = (__bfloat162float(base[j]) + change[d]) * in[i];
    if (t)
        y += (__bfloat162float(base[j + D]) + change[d + 128]) * in[i - D];
    packed[i] = __float2bfloat16(y);
}

__global__ void stagedGate(C g, C u, bf *packed) {
    int i = blockIdx.x * 256 + threadIdx.x;
    packed[i] = __float2bfloat16(silu(g[i]) * u[i]);
}

// Match the 256-thread reduction, including its 128 zero lanes. Each thread
// below lane 64 reads its two normalized values after the block barrier.
__global__ void normRotate(F x, const bf *w, int pos, int heads, const int2 *args) {
    __shared__ float values[128];
    int j = threadIdx.x, i = blockIdx.x * 128 + j;
    float v = j < 128 ? x[i] : 0.0f;
    float inv = rsqrtf(reduce(v * v) / 128 + 1e-6f);
    if (j < 128)
        values[j] = v * inv * __bfloat162float(w[j]);
    __syncthreads();
    if (j < 64) {
        pos += args->y;
        float a = values[j], b = values[j+64], s, c;
        sincosf((pos + blockIdx.x / heads) * powf(1e7f, -float(j) / 64), &s, &c);
        x[i] = a * c - b * s;
        x[i + 64] = a * s + b * c;
    }
}
