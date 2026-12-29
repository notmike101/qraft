#pragma once
#include <cuda_fp16.h>
#include "model.h"

using F = float *;
using C = const float *;
using B = const Byte *;

__device__ inline float sig(float x) {
    return 1.f / (1.f + expf(-x));
}
__device__ inline float silu(float x) {
    return x * sig(x);
}
