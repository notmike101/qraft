#pragma once
#include "../src/panel_down.cuh"

// Allocate fewer accumulators on the heavy branches without changing the
// number of outputs per warp. Keep one- and two-position paths unrolled.
template<int Type, int Threads, int Blocks, int ManyRows, int TwoRows, int Group, int Triples,
         int LongUnroll, int Order = 1>
__global__ void __launch_bounds__(Threads, Blocks)
leanDown(Bank bank, B shared, C x, F routed, F dense, const int *ids, const int *peer, int routes) {
    constexpr int Mode = Type == Q5K ? 17 : 14;
    int slot = sharedSlot<Group, Order>(routes);
    int row = (blockIdx.x * (Threads / 32) + threadIdx.x / 32) * 4;
    if (slot >= routes) {
        sharedDownPanel<4, Group, 4>(shared, x, dense, row, (slot - routes) * Group, routes / 8);
        return;
    }
    int mate = peer[slot];
    if (mate < 0)
        return;
    B w = bank.base + bank.offset(2, bank.slots) + size_t(ids[slot]) * bank.down;
    if (mate == slot) {
        downRows<Type, 1, 2, Mode, 4, 2>(w, x, routed, slot, mate, row);
    } else if (mate < 256) {
#pragma unroll 1
        for (int r=0; r<4; r+=TwoRows)
            downRows<Type, 2, 2, Mode, TwoRows, 2>(w, x, routed, slot, mate, row+r);
    } else if (Triples && ((mate >> 8) & 255) == (mate >> 16)) {
#pragma unroll 1
        for (int r=0; r<4; r+=ManyRows)
            downRows<Type, 3, LongUnroll, Mode, ManyRows, 2>(w, x, routed, slot, mate, row+r);
    } else {
#pragma unroll 1
        for (int r=0; r<4; r+=ManyRows)
            downRows<Type, 4, LongUnroll, Mode, ManyRows, 2>(w, x, routed, slot, mate, row+r);
    }
}
