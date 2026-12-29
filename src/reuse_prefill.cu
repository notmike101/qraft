// Keep new kernels out of the engine translation unit. Adding them to
// spec150.cu perturbs CUDA inlining of unrelated attention and MoE code.
#include "reuse_prefill.h"
#include "first_rows.cuh"
#include "parity_mixer.cuh"
#include "shared_strip.cuh"

namespace reuse_prefill {
void first(cudaStream_t s, B w, C input, F output, F scratch) {
    static_assert(first_rows::batch==256 && first_rows::m==12288);
    first_rows::apply<true>(s,w,input,output,scratch);
}
void mix(cudaStream_t s, int b, B down, B up, F normalized, F low, F scratch, F out) {
    auto packed = reinterpret_cast<float4 *>(normalized);
    auto panel = reinterpret_cast<float4 *>(scratch);
    packed_norm::parityDown<<<dim3(1,b/8,17),128,0,s>>>(down,packed,low,scratch);
    packed_norm::parityUp<false><<<dim3(packed_norm::width/4,b/16),128,0,s>>>(up,panel,normalized,out);
}
void activate(cudaStream_t s, C gate, C up, float4 *packed) {
    static_assert(shared_strip::batch==2048 && shared_strip::hidden==512);
    shared_strip::activatePack<<<dim3(2,shared_strip::batch/4),256,0,s>>>(gate,up,packed);
}
}
