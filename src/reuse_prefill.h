#pragma once
#include "device_math.cuh"

namespace reuse_prefill {
void first(cudaStream_t s, B w, C input, F output, F scratch);
void mix(cudaStream_t s, int b, B down, B up, F normalized, F low, F scratch, F out);
void activate(cudaStream_t s, C gate, C up, float4 *packed);
}
