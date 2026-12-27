#pragma once
#include "../src/engine.cuh"

namespace attention_test {
template <int U, bool Vector, bool Together, int Blocks>
__global__ void __launch_bounds__(256, Blocks)
    eightSplit(C query, const half *cache, const int *indices, F out, int chunks) {
    qsa_heads::fullBlock<U, Vector, Together>(query, cache, indices, out, chunks);
}
} // namespace attention_test
