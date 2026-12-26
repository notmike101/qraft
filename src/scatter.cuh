#pragma once
// At each XOR distance, keep the half of the outputs owned by this
// lane and send the complementary half to its partner. Each final lane
// contains one complete dot in the same arithmetic order as warpSum.
template <int D> __device__ __forceinline__ float reduceScatter(float (&values)[32], int lane) {
#pragma unroll
    for (int j = 0; j < D; j++) {
        float a = values[j], b = values[j + D];
        float peer = __shfl_xor_sync(0xffffffff, (lane & D) ? a : b, D);
        values[j] = (lane & D) ? peer + b : a + peer;
    }
    if constexpr (D == 1)
        return values[0];
    else
        return reduceScatter<D / 2>(values, lane);
}
