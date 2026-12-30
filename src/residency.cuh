#pragma once
#include "linear.cuh"
#include "signed_six.cuh"

// Backing storage is immutable. All three tensors for an expert share a slot.
// The same physical device allocation is laid out differently between phases.
struct Bank {
    B backing;
    Byte *base;
    int gate, down, slots;
    __host__ __device__ int bytes() const { return gate * 2 + down; }
    __host__ __device__ size_t offset(int plane, int capacity) const { return size_t(gate) * plane * capacity; }
};
constexpr int historyWidth = 320 + 10 * 512;
__global__ void recordRouting(int *out, const int *experts, const int *blocks, const Input *in, int layer) {
    int t = in->pos - 150000, i = threadIdx.x;
    if (t < 0 || t >= 512)
        return;
    out += t * historyWidth;
    if (i < 8)
        out[layer * 8 + i] = experts[i];
    if (layer % 4 == 3)
        out[320 + 512 * (layer / 4) + i] = blocks[i];
}
struct Directory {
    int histogram[256];
    float heat[256];
    int slot[256], missing[64], count, faults, calls;
    int keep, loaded, limit; // Physical ranks [0,keep) are protected. [loaded,limit) are vacant.
};

__global__ void census(Directory *dir, const int *ids, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        atomicAdd(dir->histogram + ids[i], 1);
}

// Each warp ranks one token, breaking ties by the lowest expert ID.
__device__ __forceinline__ void selectRoutes(C logits, int *ids, F weights) {
    int lane = threadIdx.x & 31;
    float scores[8];
#pragma unroll
    for (int k = 0; k < 8; k++)
        scores[k] = logits[lane + k * 32];
#pragma unroll 1
    for (int rank = 0; rank < 8; rank++) {
        MaxPair z{scores[0], lane};
#pragma unroll
        for (int j = 1; j < 8; j++)
            z = better(z, {scores[j], lane + j * 32});
        unsigned bits = __float_as_uint(z.value == 0.f ? 0.f : z.value);
        unsigned key = bits ^ (bits >> 31 ? ~0u : 0x80000000u);
        unsigned peak = __reduce_max_sync(0xffffffff, key);
        int chosen = __reduce_min_sync(0xffffffff, key == peak ? z.id : INT_MAX);
        if (z.id == chosen) {
            ids[rank] = chosen;
            weights[rank] = z.value;
        }
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (lane + j * 32 == chosen)
                scores[j] = -INFINITY;
    }
    __syncwarp();
    if (!lane) {
        float peak = weights[0], sum = 0;
        for (int j = 0; j < 8; j++) {
            weights[j] = expf(weights[j] - peak);
            sum += weights[j];
        }
        for (int j = 0; j < 8; j++)
            weights[j] /= sum;
    }
}

// Age every expert at the same rate. Never evict an expert used in this step.
// The selected slots replace the original routed IDs only after lookup.
template <bool Pair, bool Quad, bool Select, bool Mask, bool Once, bool Partition, bool Phase>
__device__ __forceinline__ void lookupRoutes(Directory *d, int *ids, float decay, int active, int *peer,
                                             C logits, F coeff, Byte *audit, F phase) {
    int e = threadIdx.x;
    [[maybe_unused]] float previous = 0;
#if defined(QRAFT_PHASE_REPLAY) && !defined(QRAFT_PHASE_EARLY)
    constexpr bool early = false;
#else
    constexpr bool early = true;
#endif
    // Issue the independent score read before the router and demand barriers.
    if constexpr (Phase && early)
        if (phase)
            previous = phase[e];
    // A warp owns one token. The first block barrier below publishes
    // every logical expert before any warp can remap it to a bank slot.
    if constexpr (Select) {
        static_assert(Pair);
        int t = e / 32;
        if (t * 8 < active)
            selectRoutes(logits + t * 256, ids + t * 8, coeff + t * 8);
    }
    using Demand = std::conditional_t<Mask, unsigned long long, int>;
    __shared__ Demand wanted[256];
    __shared__ int misses[64], count;
    __shared__ unsigned long long best;
    wanted[e] = 0;
    if (!e)
        count = 0;
    __syncthreads();
    [[maybe_unused]] bool cold = false;
    if (e < active) {
        int id = ids[e];
        // Diagnostic only. Preserve the logical route before bank remapping,
        // including rejected draft positions. calls resets between streams.
        if (audit && d->calls + active / 8 <= 4096)
            audit[8 * d->calls + e] = Byte(id);
        bool first;
        if constexpr (Mask)
            first = atomicOr(wanted + id, 1ull << e) == 0;
        else
            first = atomicAdd(wanted + id, 1) == 0;
        if constexpr (Partition) cold = d->slot[id] < 0;
        if (first && d->slot[id] < 0)
            misses[atomicAdd(&count, 1)] = id;
    }
    __syncthreads();
    int hits;
    if constexpr (Once)
        hits = wanted[e] != 0;
    else if constexpr (Mask)
        hits = __popcll(wanted[e]);
    else
        hits = wanted[e];
    float h = d->heat[e] * decay + hits;
    d->heat[e] = h;
    if constexpr (Phase) {
        if (phase) {
            if constexpr (!early)
                previous = phase[e];
            float local = previous * decay + hits;
            phase[e] = local;
            h += local;
        }
    }
    // Vacant slots are backed by immutable CPU data only. A miss assigns
    // a physical slot here and loadPackedBank fills its three planes before use.
    int assigned = 0;
    if (count) {
        int base = d->loaded;
        assigned = min(count, d->limit - base);
        if (e < assigned) {
            int id = misses[e];
            d->slot[id] = base + e;
            d->missing[e] = id;
        }
        __syncthreads();
        if (!e)
            d->loaded = base + assigned;
    }
    for (int j = assigned; j < count; j++) {
        if (!e)
            best = ~0ull;
        __syncthreads();
        unsigned long long v =
            d->slot[e] >= d->keep && !wanted[e] ? ((unsigned long long)__float_as_uint(h) << 8) | e : ~0ull;
        for (int k = 16; k; k /= 2)
            v = min(v, __shfl_xor_sync(0xffffffff, v, k));
        if (!(e & 31))
            atomicMin(&best, v);
        __syncthreads();
        if (e == int(best & 255)) {
            int id = misses[j];
            d->slot[id] = d->slot[e];
            d->slot[e] = -1;
            d->missing[j] = id;
        }
        __syncthreads();
    }
    if (!e) {
        d->count = count;
        d->faults += count;
        d->calls += active / 8;
    }
    if constexpr (Partition) {
        static_assert(Mask && Pair && Select);
        // At most eight distinct positions use an expert. The pair-only
        // path is used at width two. The other widths group four at a time.
        if (e < count) {
            auto mask = wanted[misses[e]];
            int first = __ffsll(mask);
#pragma unroll
            for (int step = 0; step < (Quad ? 4 : 2); ++step)
                mask &= mask - 1;
            peer[128 + e] = first | (__ffsll(mask) << 8);
        }
    }
    if constexpr (Mask) {
        static_assert(Pair);
        // The set bits are all occurrences of this expert in token order.
        // Build a group descriptor only at the first route in each group.
        if (e < active) {
            unsigned long long mask = wanted[ids[e]], lower = (1ull << e) - 1;
            int rank = __popcll(mask & lower), code = -1;
            if (!(rank & (Quad ? 3 : 1))) {
                auto tail = mask & ~lower;
                tail &= tail - 1;
                code = tail ? __ffsll(tail) - 1 : e;
                if constexpr (Quad) {
                    tail &= tail - 1;
                    if (tail) {
                        int third = __ffsll(tail) - 1;
                        tail &= tail - 1;
                        int fourth = tail ? __ffsll(tail) - 1 : third;
                        code |= (third << 8) | (fourth << 16);
                    }
                }
            }
            peer[e] = code;
            if constexpr (Partition)
                peer[64 + e] = cold ? -1 : code;
        }
    } else if constexpr (Pair) {
        // Each logical expert occurs at most once per token. Pair
        // consecutive occurrences in token order without global atomics.
        __shared__ int selected[64];
        if (e < active)
            selected[e] = ids[e];
        __syncthreads();
        if (e < active) {
            int rank = 0, next = e;
            [[maybe_unused]] int third = e, fourth = e;
            for (int j = 0; j < active; j++) {
                if (selected[j] == selected[e]) {
                    if (j < e)
                        ++rank;
                    else if (j > e) {
                        if (next == e)
                            next = j;
                        else if constexpr (Quad) {
                            if (third == e)
                                third = j;
                            else if (fourth == e)
                                fourth = j;
                        }
                    }
                }
            }
            if constexpr (Quad) {
                int code = next;
                if (third != e)
                    code |= (third << 8) | ((fourth != e ? fourth : third) << 16);
                peer[e] = (rank & 3) ? -1 : code;
            } else
                peer[e] = (rank & 1) ? -1 : next;
        }
    }
    if (e < active)
        ids[e] = d->slot[ids[e]];
}

template <bool Pair = false, bool Quad = false, bool Select = false, bool Mask = false,
          bool Once = false, bool Partition = false>
__global__ void lookupBank(Directory *d, int *ids, float decay = .985f, int active = 8, int *peer = nullptr,
                           C logits = nullptr, F coeff = nullptr, Byte *audit = nullptr
#ifdef QRAFT_PHASE_REPLAY
                           , F phase = nullptr
#endif
                           ) {
#ifdef QRAFT_PHASE_REPLAY
    lookupRoutes<Pair, Quad, Select, Mask, Once, Partition, true>(
        d, ids, decay, active, peer, logits, coeff, audit, phase);
#else
    lookupRoutes<Pair, Quad, Select, Mask, Once, Partition, false>(
        d, ids, decay, active, peer, logits, coeff, audit, nullptr);
#endif
}

template <bool Batch, bool Quad = false>
__global__ void lookupPhaseBank(Directory *d, int *ids, float decay, int active, int *peer,
                                C logits, F coeff, Byte *audit, F phase) {
    lookupRoutes<Batch, Quad, Batch, Batch, true, Batch, true>(
        d, ids, decay, active, peer, logits, coeff, audit, phase);
}

// All graphs address the first history. Switch once per phase on the same
// stream as the graph launches, even if the last known group has width eight.
constexpr int phaseEntries = 40 * 256;
__global__ void switchPhaseHeat(F heat, const Directory *prior) {
    int l = blockIdx.x, e = threadIdx.x, i = l * 256 + e;
    if (prior) {
        heat[i] = heat[i + phaseEntries] = prior[l].heat[e];
    } else {
        float old = heat[i];
        heat[i] = heat[i + phaseEntries];
        heat[i + phaseEntries] = old;
    }
}

// The PCIe payload stays contiguous. Transpose 32 superblocks in shared
// memory as they enter their slot. All three planes have 4096 superblocks.
template <bool InPlace = false, bool Codes = false, bool HostPacked = false>
__global__ void loadPackedBank(Bank a, const Directory *d, bool initial, bool planes = false,
                               bool serial = false) {
    int end = serial ? d->count : int(blockIdx.y) + 1;
    for (int rank = blockIdx.y; rank < end; rank++) {
        if (!initial && rank >= d->count)
            return;
        int e = initial ? rank : d->missing[rank], slot = d->slot[e];
        if (slot < 0)
            return;
        int plane = blockIdx.z, stride = plane == 2 ? a.down : a.gate, bytes = stride / 4096;
        B src = a.backing + a.offset(plane, 256) + e * stride;
        Byte *dest = a.base + a.offset(plane, a.slots) + size_t(slot) * stride;
        // Relocation already preserves the packed Q4/Q5 planes. The
        // Legacy host pack leaves Q6 raw. Complete packing uses copyPlanes instead.
        if constexpr (HostPacked) {
            static_assert(Codes);
            if (bytes != 210) {
                if constexpr (!InPlace) {
                    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < stride / 16;
                         j += gridDim.x * blockDim.x)
                        reinterpret_cast<uint4 *>(dest)[j] = reinterpret_cast<const uint4 *>(src)[j];
                }
                continue;
            }
        }
        // Each CTA owns disjoint tiles and stages a whole tile before writing.
        if constexpr (InPlace)
            src = dest;
        __shared__ uint4 raw[420];
        int i = threadIdx.x, lane = i & 31;
        for (int tile = blockIdx.x; tile < 128; tile += gridDim.x) {
            int offset = tile * bytes * 32;
            for (int j = i; j < bytes * 2; j += 128)
                raw[j] = ((const uint4 *)(src + offset))[j];
            __syncthreads();
            Byte *out = dest + offset;
            if (bytes == 210) {
                for (int b = i / 32; b < 32; b += 4) {
                    B p = (B)raw + b * 210;
                    ((uchar4 *)out)[b * 32 + lane] =
                        make_uchar4(p[lane], p[32 + lane], p[64 + lane], p[96 + lane]);
                    ((unsigned short *)(out + 128 * 32))[b * 32 + lane] =
                        unsigned(p[128 + lane]) | (unsigned(p[160 + lane]) << 8);
                    if (lane < 16)
                        out[192 * 32 + b * 16 + (lane % 2) * 8 + lane / 2] = p[192 + lane];
                    if (!lane)
                        ((half *)(out + 208 * 32))[b] = *(const half *)(p + 208);
                }
            } else {
                int header = bytes - 128;
                for (int b = i / 32; b < 32; b += 4) {
                    B p = (B)raw + b * bytes;
                    Byte *y = out + b * bytes;
                    if constexpr (Codes) {
                        if (header == 48) {
                            // Eight Q5 codes per lane, six in the first 30 bits,
                            // the last pair carried by the remaining ten bits.
                            if (lane < 4)
                                ((unsigned *)y)[lane] = ((const unsigned *)p)[lane];
                            unsigned hi = p[16 + lane], bits = 0;
#pragma unroll
                            for (int j = 0; j < 6; j++) {
                                unsigned code = ((p[48 + lane + (j / 2) * 32] >> (4 * (j % 2))) & 15) |
                                                (((hi >> j) & 1) << 4);
                                bits |= code << (5 * j);
                            }
                            unsigned last = p[144 + lane];
                            unsigned tail =
                                (last & 15) | (((hi >> 6) & 1) << 4) | ((last >> 4) << 5) | ((hi >> 7) << 9);
                            ((unsigned *)(y + 48))[lane] = bits | (tail << 30);
                            y[16 + lane] = tail >> 2;
                            continue;
                        }
                    }
                    if (planes) {
                        if (!lane)
                            ((uint4 *)(out + 4096))[b] = *(const uint4 *)p;
                        if (header == 48)
                            out[4608 + b * 32 + lane] = p[16 + lane];
                        y = out + b * 128;
                    } else if (lane < header / 4)
                        ((unsigned *)y)[lane] = ((const unsigned *)p)[lane];
                    p += header;
                    ((uchar4 *)(planes ? y : y + header))[lane] =
                        make_uchar4(p[lane], p[lane + 32], p[lane + 64], p[lane + 96]);
                }
            }
            __syncthreads();
        }
    }
}
// Four successive warp-strided activation components occupy one float4.
template <bool Vector> __device__ __forceinline__ float routeValue(C x, int base, int j, int lane) {
    if constexpr (Vector) {
        auto v = ((const float4 *)x)[base / 4 + (j / 4) * 32 + lane];
        return j % 4 == 0 ? v.x : j % 4 == 1 ? v.y : j % 4 == 2 ? v.z : v.w;
    } else
        return x[base + j * 32 + lane];
}
template <bool Pair = false, bool Vector = false, bool Signed = false>
__device__ inline float packedDownQ6(B src, C x, int row, C other = nullptr, F second = nullptr) {
    [[maybe_unused]] float aux = 0;
    int l = threadIdx.x & 31;
    B tile = src + (row / 16) * (210 * 32);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int b = (row % 16) * 2 + j;
        unsigned q = ((const unsigned *)tile)[b * 32 + l];
        unsigned hi = ((const unsigned short *)(tile + 128 * 32))[b * 32 + l];
        uint2 s = ((const uint2 *)(tile + 192 * 32))[b * 2 + l / 16];
        float d = __half2float(((const half *)(tile + 208 * 32))[b]);
#pragma unroll
        for (int t = 0; t < 8; t++) {
            int lo = (q >> (16 * (t / 4) + 8 * (t % 2) + 4 * ((t / 2) % 2))) & 15;
            int sc = (signed char)((t < 4 ? s.x : s.y) >> (8 * (t % 4)));
            int quant = lo + 16 * ((hi >> (t * 2)) & 3) - 32;
            float value=Signed?sixValue<2>(q,hi,s,t):float(sc*quant);
            sum += routeValue<Vector>(x, j * 256, t, l) * d * value;
            if constexpr (Pair)
                aux += routeValue<Vector>(other, j * 256, t, l) * d * value;
        }
    }
    if constexpr (Pair)
        *second = warpSum(aux);
    return warpSum(sum);
}
__global__ void fillBank(Bank a, const Directory *d, bool initial) {
    int rank = blockIdx.y;
    if (!initial && rank >= d->count)
        return;
    int e = initial ? rank : d->missing[rank];
    int slot = d->slot[e];
    if (slot < 0)
        return;
    // One 16-byte vector at a time, with consecutive addresses in each warp.
    int p = blockIdx.z, stride = p == 2 ? a.down : a.gate;
    auto src = (const uint4 *)(a.backing + a.offset(p, 256) + e * stride);
    auto dst = (uint4 *)(a.base + a.offset(p, a.slots) + size_t(slot) * stride);
    for (int i = blockIdx.x * 128 + threadIdx.x; i < stride / 16; i += gridDim.x * 128)
        dst[i] = src[i];
}
// Each format group shares its slots. No other layer is using the pool
// while this kernel runs. Only a miss needs a search beyond this layer.
template <bool ShortKey = false>
__global__ void poolRoute(C logits, int *ids, F weights, Directory *all, int layer, float decay) {
    int i = threadIdx.x;
    auto d = all + layer;
    int first = layer < 16 ? 0 : layer < 24 ? 16 : 24, end = layer < 16 ? 16 : layer < 24 ? 24 : 40;
    __shared__ int selected[8], wanted[256], resident[256], miss[8], count;
    __shared__ float top[8];
    __shared__ unsigned long long victim;
    int slot = d->slot[i];
    float h = d->heat[i] * decay;
    resident[i] = slot;
    wanted[i] = 0;
    if (!i)
        count = 0;
    __syncthreads();
    if (i < 32) {
        unsigned scores[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = logits[i + 32 * j];
            unsigned bits = __float_as_uint(v == 0.f ? 0.f : v);
            scores[j] = bits ^ (bits >> 31 ? ~0u : 0x80000000u);
        }
        bool done = false;
        if constexpr (ShortKey) {
            // For the highest 2^24-1 distinct bit patterns, encode the exact
            // ordered distance and inverse expert ID. Zero is the invalid key.
            unsigned largest = 0;
#pragma unroll
            for (int j = 0; j < 8; j++)
                largest = max(largest, scores[j]);
            largest = __reduce_max_sync(0xffffffff, largest);
            unsigned base = largest > 0xffffffu ? largest - 0xffffffu : 0;
            unsigned key[8];
            int n = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                bool in = scores[j] > base;
                n += in;
                key[j] = in ? ((scores[j] - base) << 8) | (255u - i - j * 32) : 0;
            }
            done = __reduce_add_sync(0xffffffff, n) >= 8;
            if (done) {
                unsigned mine = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    unsigned peak = 0;
#pragma unroll
                    for (int j = 0; j < 8; j++)
                        peak = max(peak, key[j]);
                    peak = __reduce_max_sync(0xffffffff, peak);
                    if (i == k)
                        mine = peak;
#pragma unroll
                    for (int j = 0; j < 8; j++)
                        if (key[j] == peak)
                            key[j] = 0;
                }
                if (i < 8) {
                    int chosen = 255 - (mine & 255);
                    selected[i] = chosen;
                    wanted[chosen] = 1;
                    unsigned score = base + (mine >> 8);
                    top[i] = __uint_as_float(score ^ (score >> 31 ? 0x80000000u : ~0u));
                    unsigned missing = __ballot_sync(255, resident[chosen] < 0);
                    if (!i)
                        count = __popc(missing);
                    if (missing & (1u << i))
                        miss[__popc(missing & ((1u << i) - 1))] = chosen;
                }
            }
        }
        if (!done) {
#pragma unroll 1
            for (int k = 0; k < 8; ++k) {
                unsigned peak = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    peak = max(peak, scores[j]);
                peak = __reduce_max_sync(0xffffffff, peak);
                int id = INT_MAX;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (scores[j] == peak)
                        id = min(id, i + j * 32);
                int chosen = __reduce_min_sync(0xffffffff, id);
                if (i == k) {
                    selected[k] = chosen;
                    wanted[chosen] = 1;
                    top[k] = __uint_as_float(peak ^ (peak >> 31 ? 0x80000000u : ~0u));
                    if (resident[chosen] < 0)
                        miss[atomicAdd(&count, 1)] = chosen;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (i + j * 32 == chosen)
                        scores[j] = 0;
            }
        }
    }
    __syncthreads();
    h += wanted[i];
    d->heat[i] = h;
    if (i == 0) {
        float sum = 0, w[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            w[k] = expf(top[k] - top[0]);
            sum += w[k];
        }
#pragma unroll
        for (int k = 0; k < 8; k++)
            weights[k] = w[k] / sum;
    }
    if (i == 32) {
        d->count = count;
        d->calls++;
        d->faults += count;
    }
    for (int j = 0; j < count; ++j) {
        if (!i)
            victim = ~0ull;
        __syncthreads();
        unsigned long long best = ~0ull;
        for (int l = first; l < end; l++) {
            if (all[l].slot[i] >= 0 && !(l == layer && wanted[i])) {
                unsigned key = __float_as_uint(all[l].heat[i]);
                best = min(best, ((unsigned long long)key << 16) | unsigned(l * 256 + i));
            }
        }
        for (int k = 16; k; k /= 2)
            best = min(best, __shfl_xor_sync(0xffffffff, best, k));
        if (!(i & 31))
            atomicMin(&victim, best);
        __syncthreads();
        if (i == int(victim & 255)) {
            int id = miss[j], l = int(victim >> 8) & 255;
            resident[id] = d->slot[id] = all[l].slot[i];
            all[l].slot[i] = -1;
            d->missing[j] = id;
        }
        __syncthreads();
    }
    if (i < 8)
        ids[i] = resident[selected[i]];
}

// The backing and the live cache share their physical format on all three
// planes. Protect the current directory until the final consumer is done.
template <int First> __global__ void copyPlanes(Bank bank, const Directory *dir) {
    int plane = First + blockIdx.z;
    int stride = plane == 2 ? bank.down : bank.gate;
    int count = dir->count;
    for (int i = 0; i < count; ++i) {
        int id = dir->missing[i], slot = dir->slot[id];
        B src = bank.backing + bank.offset(plane, 256) + id * stride;
        Byte *dst = bank.base + bank.offset(plane, bank.slots) + size_t(slot) * stride;
        for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < stride / 16; j += gridDim.x * blockDim.x)
            reinterpret_cast<uint4 *>(dst)[j] = reinterpret_cast<const uint4 *>(src)[j];
    }
}
