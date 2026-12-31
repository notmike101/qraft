#pragma once
#include "panel_down.cuh"

// After coldGate the side stream owns complete gate outputs and all three
// planes for each miss. Use the same leaders and FP32 arithmetic as panelDown.
// The main stream projects only resident leaders plus the shared expert.
__global__ void __launch_bounds__(128, 5)
    coldDownQ6(Bank bank, const Directory *dir, C x, F routed, const int *peer) {
    const int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    for (int i = blockIdx.y; i < dir->count; i += gridDim.y) {
        int id = dir->missing[i];
        B w = bank.base + bank.offset(2, bank.slots) + size_t(dir->slot[id]) * bank.down;
        for (int list = peer[128 + i]; list; list >>= 8) {
            int slot = (list & 255) - 1, mate = peer[slot];
            if (mate == slot)
                downRows<Q6K, 1, 2, 14, 4, 2>(w, x, routed, slot, mate, row);
            else if (mate < 256)
                downRows<Q6K, 2, 2, 14, 4, 2>(w, x, routed, slot, mate, row);
            else if (((mate >> 8) & 255) == (mate >> 16))
                downRows<Q6K, 3, 2, 14, 4, 2>(w, x, routed, slot, mate, row);
            else
                downRows<Q6K, 4, 2, 14, 4, 2>(w, x, routed, slot, mate, row);
        }
    }
}

inline void launchColdDown(cudaStream_t side, Bank bank, const Directory *dir, C x, F routed,
                           const int *peer) {
    require(bank.down == 860160, "cold down requires signed Q6");
    coldDownQ6<<<dim3(128, 2), 128, 0, side>>>(bank, dir, x, routed, peer);
}
