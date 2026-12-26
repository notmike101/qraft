#pragma once
// Two warps per hidden channel. The gate warp hands its reduced scalars
// to the up warp through shared memory. No change to either dot product.
template <int Type, int Count, int Unroll, bool Joint>
__device__ __forceinline__ void pairedDot(B w, C x, F out, int row, int slot, int mate, bool up, float *gate) {
    constexpr int bytes = Type == Q4K ? 144 : 176;
    int lane = threadIdx.x & 31;
    int ids[4] = {slot, mate & 255, (mate >> 8) & 255, (mate >> 16) & 255};
    float sums[Count] = {};
    w += row * 8 * bytes;
#pragma unroll Unroll
    for (int k = 0; k < 2048; k += 256, w += bytes) {
        PackedExpertTile<Type> tile(w, lane);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float a = tile.template decode<17>(j);
#pragma unroll
            for (int i = 0; i < Count; i++)
                sums[i] += a * x[(ids[i] / 8) * 2048 + k + 32 * j + lane];
        }
    }
    if constexpr (Joint) {
        float a = finishTile<Count>(sums, lane);
#pragma unroll
        for (int i = 0; i < Count; i++)
            sums[i] = a;
    } else {
#pragma unroll
        for (int i = 0; i < Count; i++)
            sums[i] = warpSum(sums[i]);
    }
#pragma unroll
    for (int i = 0; i < Count; i++)
        if (!up && lane == (Joint ? i * (32 / Count) : 0))
            gate[i] = sums[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Count; i++)
        if (up && lane == (Joint ? i * (32 / Count) : 0) && (i != 3 || ids[3] != ids[2]))
            out[(ids[i] / 8) * 9216 + (ids[i] % 8) * 512 + row] = silu(gate[i]) * sums[i];
}

template <int Type, int Threads, int Blocks, int Unroll, bool Joint, bool Adjacent>
__global__ void __launch_bounds__(Threads, Blocks)
    pairedGate(Bank bank, B g, B u, C x, F out, const int *ids, const int *peer, int routes) {
    constexpr int rows = Threads / 64;
    static_assert(Threads % 64 == 0);
    __shared__ float scratch[rows][4];
    int warp = threadIdx.x / 32;
    int r = Adjacent ? warp / 2 : warp % rows;
    bool up = Adjacent ? warp % 2 : warp >= rows;
    int row = blockIdx.x * rows + r;
    int slot = sharedSlot<2, 2>(routes);
    if (slot >= routes) {
        int first = 2 * (slot - routes), tokens = routes / 8;
        float sums[2] = {};
        sharedBatchDot<2048, 512, 2048, 2, 8>(up ? u : g, x, row, first, tokens, sums);
        if (!up && !(threadIdx.x & 31)) {
            scratch[r][0] = sums[0];
            scratch[r][1] = sums[1];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (up && !(threadIdx.x & 31) && first + i < tokens)
                out[(first + i) * 9216 + 4096 + row] = silu(scratch[r][i]) * sums[i];
        return;
    }
    // All rows of this CTA follow the same route, including at the barrier.
    int mate = peer[slot];
    if (mate < 0)
        return;
    B w = bank.base + size_t(ids[slot]) * bank.gate + (up ? bank.offset(1, bank.slots) : 0);
    if (mate == slot)
        pairedDot<Type, 1, Unroll, Joint>(w, x, out, row, slot, mate, up, scratch[r]);
    else if (mate < 256)
        pairedDot<Type, 2, Unroll, Joint>(w, x, out, row, slot, mate, up, scratch[r]);
    else
        pairedDot<Type, 4, Unroll, Joint>(w, x, out, row, slot, mate, up, scratch[r]);
}
