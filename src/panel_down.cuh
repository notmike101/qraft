#pragma once
#include "row_down.cuh"
#include "shared_batch.cuh"

// Keep the shared expert's Q8 weight bytes live for several positions.
// The output order remains [token][row]. Each lane follows packedDot's
// activation * scale rounding and the same 16 FMAs before the XOR tree.
template <int Rows, int Group, int Unroll>
__device__ __forceinline__ void sharedDownPanel(B w, C input, F out, int row, int first, int batch) {
    constexpr int N = Rows * Group;
    static_assert(N <= 32 && (N & (N - 1)) == 0);
    int lane = threadIdx.x & 31;
    float sums[N] = {};
    C x[Group];
#pragma unroll
    for (int t = 0; t < Group; ++t)
        x[t] = input + min(first + t, batch - 1) * 9216 + 4096 + lane;
#pragma unroll Unroll
    for (int k = 0; k < 4; ++k) {
        float a[Group][4];
#pragma unroll
        for (int t = 0; t < Group; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                a[t][j] = x[t][k * 128 + j * 32];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int block = (row + r) * 4 + k;
            char4 q = reinterpret_cast<const char4 *>(w)[block * 32 + lane];
            uint2 d = reinterpret_cast<const uint2 *>(w + 2048 * 512)[block];
#pragma unroll
            for (int t = 0; t < Group; ++t) {
                auto &s = sums[t * Rows + r];
                s += a[t][0] * __half2float(__ushort_as_half(d.x & 65535)) * q.x;
                s += a[t][1] * __half2float(__ushort_as_half(d.x >> 16)) * q.y;
                s += a[t][2] * __half2float(__ushort_as_half(d.y & 65535)) * q.z;
                s += a[t][3] * __half2float(__ushort_as_half(d.y >> 16)) * q.w;
            }
        }
    }
    float sum = finishTile<N>(sums, lane);
    int id = lane / (32 / N), token = first + id / Rows;
    if (lane % (32 / N) == 0 && token < batch)
        out[token * 2048 + row + id % Rows] = sum;
}

// Distribute shared work within the routed grid. One physical expert
// leader still scatters into the original one, two or four route slots.
template <int Type, int Blocks, int Mode, int Group, int Order, int Unroll, int Triple = 0,
          bool Vector = false, int RoutedUnroll = 2>
__global__ void __launch_bounds__(128, Blocks)
    panelDown(Bank bank, B shared, C x, F routed, F dense, const int *ids, const int *peer, int routes) {
    int slot = sharedSlot<Group, Order>(routes);
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    if (slot >= routes) {
        sharedDownPanel<4, Group, Unroll>(shared, x, dense, row, (slot - routes) * Group, routes / 8);
        return;
    }
    int mate = peer[slot];
    if (mate < 0)
        return;
    B w = bank.base + bank.offset(2, bank.slots) + size_t(ids[slot]) * bank.down;
    if (mate == slot)
        downRows<Type, 1, RoutedUnroll, Mode, 4, 2, Vector>(w, x, routed, slot, mate, row);
    // Triple = -1 is restricted to two positions, each with distinct top-8 IDs.
    else if (Triple == -1 || mate < 256)
        downRows<Type, 2, RoutedUnroll, Mode, 4, 2, Vector>(w, x, routed, slot, mate, row);
    else if (Triple == 1 || (Triple == 2 && ((mate >> 8) & 255) == (mate >> 16)))
        downRows<Type, 3, RoutedUnroll, Mode, 4, 2, Vector>(w, x, routed, slot, mate, row);
    else
        downRows<Type, 4, RoutedUnroll, Mode, 4, 2, Vector>(w, x, routed, slot, mate, row);
}

inline void launchPanelDown(cudaStream_t s, Bank bank, B shared, C x, F routed, F dense, const int *ids,
                            const int *peer, int batch) {
    int routes = batch * 8;
    dim3 pairs(128, routes + (batch + 1) / 2), quads(128, routes + (batch + 3) / 4);
    if (bank.down == 720896) {
        if (batch == 3 || batch == 4)
            panelDown<Q5K, 7, 17, 4, 1, 4, 2>
                <<<quads, 128, 0, s>>>(bank, shared, x, routed, dense, ids, peer, routes);
        else
            panelDown<Q5K, 7, 17, 2, 0, 4>
                <<<pairs, 128, 0, s>>>(bank, shared, x, routed, dense, ids, peer, routes);
    } else if (batch == 2)
        panelDown<Q6K, 5, 14, 2, 1, 4><<<pairs, 128, 0, s>>>(bank, shared, x, routed, dense, ids, peer, routes);
    else
        panelDown<Q6K, 5, 14, 4, 1, 4, 2>
            <<<quads, 128, 0, s>>>(bank, shared, x, routed, dense, ids, peer, routes);
}
