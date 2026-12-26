#pragma once
#include "dual.cuh"

// Both streams read the original peer table. Resident gates use the filtered
// copy at +64. For each missing expert, +128 packs the one or two leaders.
// Each leader is a route index plus one, so zero can mark an absent group.
template <int Type, bool Fused>
__global__ void __launch_bounds__(128, 6)
    coldGate(Bank bank, const Directory *dir, C input, F out, const int *peer) {
    const int n = dir->count;
    if (!n)
        return;
    constexpr int bytes = Type == Q4K ? 144 : 176;
    constexpr int stripe = 4 * 8 * bytes;
    constexpr int words = stripe / sizeof(uint4);
    __shared__ uint4 staging[Fused ? 2 * words : 1];
    const int tid = threadIdx.x;
    // The first sixteen CTAs own the entire down plane. No gate CTA reads
    // that plane, and the main stream joins this kernel before any down work.
    if (blockIdx.x < 16) {
        for (int i = 0; i < n; ++i) {
            int id = dir->missing[i];
            const auto src =
                reinterpret_cast<const uint4 *>(bank.backing + bank.offset(2, 256) + size_t(id) * bank.down);
            auto dst = reinterpret_cast<uint4 *>(bank.base + bank.offset(2, bank.slots) +
                                                 size_t(dir->slot[id]) * bank.down);
            for (int j = blockIdx.x * 128 + tid; j < bank.down / 16; j += 16 * 128)
                dst[j] = src[j];
        }
        return;
    }
    const int tile = blockIdx.x - 16;
    for (int i = 0; i < n; ++i) {
        const int id = dir->missing[i];
        const size_t offset = size_t(dir->slot[id]) * bank.gate + tile * stripe;
        B weights = bank.base + offset;
        size_t pitch = bank.offset(1, bank.slots);
        if constexpr (Fused) {
            // Each CTA owns four complete rows of both planes. Publish them
            // to the device cache and use those same bytes for this request.
#pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                auto src = reinterpret_cast<const uint4 *>(bank.backing + bank.offset(plane, 256) +
                                                           size_t(id) * bank.gate + tile * stripe);
                auto dst = reinterpret_cast<uint4 *>(bank.base + bank.offset(plane, bank.slots) + offset);
#pragma unroll
                for (int k = 0; k < words; k += 128) {
                    const int j = k + tid;
                    if (j < words) {
                        uint4 v = src[j];
                        dst[j] = v;
                        staging[plane * words + j] = v;
                    }
                }
            }
            __syncthreads();
            weights = reinterpret_cast<B>(staging);
            pitch = stripe;
        }
        // Leaders refer to the full route table, including repeats on later
        // positions. The shared expert always executes on the main stream.
        for (int list = peer[128 + i]; list; list >>= 8) {
            int slot = (list & 255) - 1, mate = peer[slot];
            F dest = out + tile * 4;
            if (mate == slot)
                dualProduct<Type, 1, false, false, false, 2, 17>(weights, pitch, input, dest, tid / 32, slot,
                                                                 mate);
            else if (mate < 256)
                dualProduct<Type, 2, false, false, false, 2, 17>(weights, pitch, input, dest, tid / 32, slot,
                                                                 mate);
            else
                dualProduct<Type, 4, false, false, false, 2, 17>(weights, pitch, input, dest, tid / 32, slot,
                                                                 mate);
        }
        if constexpr (Fused) {
            if (i + 1 < n)
                __syncthreads();
        }
    }
}

// Mode 1 stages gate and up once per CTA. Mode 2 uses a separate upload
// before the side-stream kernel. Both reuse the v17 fork and join events.
inline void launchColdGate(int mode, cudaStream_t side, Bank bank, const Directory *d, C x, F out,
                           const int *peer) {
    if (mode == 2)
        copyPlanes<0><<<dim3(8, 1, 2), 128, 0, side>>>(bank, d);
    if (bank.gate == 589824) {
        if (mode == 1)
            coldGate<Q4K, true><<<144, 128, 0, side>>>(bank, d, x, out, peer);
        else
            coldGate<Q4K, false><<<144, 128, 0, side>>>(bank, d, x, out, peer);
    } else {
        if (mode == 1)
            coldGate<Q5K, true><<<144, 128, 0, side>>>(bank, d, x, out, peer);
        else
            coldGate<Q5K, false><<<144, 128, 0, side>>>(bank, d, x, out, peer);
    }
}
