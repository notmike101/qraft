#pragma once
#include "warp_finish.cuh"
// One warp handles both products of a single gated channel. Keep the
// activation in a register across gate and up, with separate FP32 chains.
template <int Type> struct PackedExpertTile {
    unsigned sc[2], mn[2], words, high;
    float d, m;
#ifdef Q4_PLANAR
    __device__ __forceinline__ explicit PackedExpertTile(B ptr, int lane) {
        init(*reinterpret_cast<const uint4 *>(ptr));
        words = reinterpret_cast<const unsigned *>(ptr + (Type == Q4K ? 16 : 48))[lane];
        high = Type == Q5K ? ptr[16 + lane] : 0;
    }
    __device__ __forceinline__ PackedExpertTile(uint4 header, unsigned q, unsigned hi)
        : words(q), high(hi) { init(header); }
    __device__ __forceinline__ void init(uint4 h) {
        static_assert(Type == Q4K || Type == Q5K);
        d = __half2float(__ushort_as_half(h.x & 65535));
        m = __half2float(__ushort_as_half(h.x >> 16));
        sc[0] = h.y & 0x3f3f3f3fu;
        sc[1] = (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u);
        mn[0] = h.z & 0x3f3f3f3fu;
        mn[1] = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u);
    }
#else
    __device__ __forceinline__ explicit PackedExpertTile(B ptr, int lane) {
        static_assert(Type == Q4K || Type == Q5K);
        uint4 h = *reinterpret_cast<const uint4 *>(ptr);
        d = __half2float(__ushort_as_half(h.x & 65535));
        m = __half2float(__ushort_as_half(h.x >> 16));
        sc[0] = h.y & 0x3f3f3f3fu;
        sc[1] = (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u);
        mn[0] = h.z & 0x3f3f3f3fu;
        mn[1] = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u);
        words = reinterpret_cast<const unsigned *>(ptr + (Type == Q4K ? 16 : 48))[lane];
        high = Type == Q5K ? ptr[16 + lane] : 0;
    }
#endif
    __device__ __forceinline__ int quant(int j) const {
        int l;
        if constexpr (Type == Q5K)
            l = j < 6 ? (words >> (j * 5)) & 31 : j == 6 ? (words >> 30) | ((high & 7) << 2) : high >> 3;
        else
            l = (words >> (j * 4)) & 15;
        return l;
    }
    __device__ __forceinline__ float weight(int j) const {
        int l = quant(j);
        int s = (sc[j / 4] >> (8 * (j % 4))) & 63;
        int bias = (mn[j / 4] >> (8 * (j % 4))) & 63;
        return d * (s * l) - m * bias;
    }
    template <int Mode> __device__ __forceinline__ float decode(int j) const {
        if constexpr (Mode == 0) return weight(j);
        int s = __byte_perm(sc[j / 4], 0u, 0x4440u + j % 4);
        int b = __byte_perm(mn[j / 4], 0u, 0x4440u + j % 4);
        int l = quant(j);
        if constexpr (Mode >= 12 && Mode <= 21) {
            // Keep some quant bits in place. A product p shifted left by h
            // represents exactly 2^(23-h) + p when added to this float's
            // bit pattern. The largest product is 63*15 (Q4) or 63*31 (Q5).
            // Both fit in the significand with h <= 12.
            constexpr int Bits = Type == Q4K ? 4 : 5;
            constexpr int Group = Mode == 16 || Mode == 19 ? 1 :
                                  Mode == 13 || Mode == 18 || Mode == 21 ? 2 :
                                  Mode == 14 ? 3 : Mode == 15 ? 4 : (Type == Q4K ? 4 : 3);
            int shift = (j % Group) * Bits;
            unsigned word = words >> (Bits * (j / Group) * Group);
            if constexpr (Type == Q5K) {
                // The first six quants occupy 30 bits of words. The last
                // pair spans the two remaining bits and the side byte.
                if (j >= 6) {
                    word = (words >> 30) | (high << 2);
                    shift = (j - 6) * 5;
                } else if (shift > 12) {
                    word = words >> (j * 5);
                    shift = 0;
                }
            }
            unsigned raw = word & (((1u << Bits) - 1) << shift);
            if constexpr (Group == 1) {
                raw = l;
                shift = 0;
            }
            unsigned base = 0x4b000000u - (unsigned(shift) << 23);
            float value = __uint_as_float(base + unsigned(s) * raw) - __uint_as_float(base);
            // Compare immediate selectors with the original PRMT spelling.
            // The thread index varies only in bytes that are never selected.
            unsigned bits;
            if constexpr (Mode >= 19)
                bits = __byte_perm(mn[j / 4], 0x4b000000u | (threadIdx.x & 255), 0x7550u + j % 4);
            else if constexpr (Mode >= 16)
                bits = __byte_perm(0x4b000000u, mn[j / 4], 0x3004u + j % 4);
            else
                bits = __byte_perm(mn[j / 4], 0x4b000000u, 0x7440u + j % 4);
            float bf = __uint_as_float(bits);
            return d * value - __fmaf_rn(m, bf, -8388608.f * m);
        }
        if constexpr (Mode >= 4 && Mode <= 9) {
            // A byte permute builds the exact FP32 value 2^23 + bias.
            // Multiplication by 2^23 is exact for all finite half scales.
            // Fused subtraction removes the offset before rounding.
            constexpr float center = 8388608.f;
            float bf = __uint_as_float(__byte_perm(mn[j / 4], 0x4b000000u, 0x7440u + j % 4));
            float qf = __uint_as_float(0x4b000000u + unsigned(s * l));
            float bias = Mode == 4 || Mode == 7 ? m * (bf - center) : __fmaf_rn(m,bf,-center*m);
            if constexpr (Mode == 6 || Mode == 7)
                return __fmaf_rn(d,qf,-center*d) - bias;
            if constexpr (Mode == 8)
                return d * (s * l) - bias;
            if constexpr (Mode == 9)
                return __fmaf_rn(d,qf,-center*d) - m * b;
            return d * (qf - center) - bias;
        }
        if constexpr (Mode == 2)
            return (d * float(s)) * float(l) - m * float(b);
        if constexpr (Mode == 3) {
            // Both integers fit in eleven bits. Centering at 2^23 keeps
            // every input exactly representable through conversion.
            float q = __uint_as_float(0x4b000000u + unsigned(s * l)) - 8388608.f;
            return d * q - m * b;
        }
        return d * (s * l) - m * b;
    }
    // A half scale has at most 11 significant bits. Multiplication by the
    // 6-bit group scale and a 4/5-bit quant stays exact in FP32. Parallelize
    // the scale and bias products across the lanes before applying each quant.
    __device__ __forceinline__ float coefficient(int lane) const {
        unsigned scales = lane & 4 ? sc[1] : sc[0], minima = lane & 4 ? mn[1] : mn[0];
        unsigned v = (lane & 8 ? minima : scales) >> (8 * (lane & 3));
        return (lane & 8 ? m : d) * float(v & 63);
    }
    // A lane supplies a scale or minimum for one 32-element subgroup.
    // Half * unsigned six-bit integer needs at most 17 significant bits.
    __device__ __forceinline__ float laneScale(int lane) const {
        unsigned scales = lane & 4 ? sc[1] : sc[0], minima = lane & 4 ? mn[1] : mn[0];
        unsigned v = lane & 8 ? minima : scales;
        unsigned z = __byte_perm(0x4b000000u, v, 0x3004u + (lane & 3));
        float f = lane & 8 ? m : d;
        return __fmaf_rn(f, __uint_as_float(z), -8388608.f * f);
    }
    template <int Mode> __device__ __forceinline__ float laneQuant(int j) const {
        // Keep bits of the quant in place. The exponent sets the ULP
        // so subtracting the base exactly recovers the unshifted code.
        constexpr int bits = Type == Q4K ? 4 : 5;
        constexpr int group = Mode == 24 ? 1 : Mode == 25 ? (Type == Q4K ? 5 : 4) :
                              (Type == Q4K ? 4 : 3);
        int shift = (j % group) * bits;
        unsigned word = words >> (bits * (j / group) * group);
        if constexpr (Type == Q5K) {
            if (j >= 6) {
                word = (words >> 30) | (high << 2);
                shift = (j - 6) * 5;
            }
        }
        unsigned base = 0x4b000000u - (unsigned(shift) << 23);
        unsigned mask = ((1u << bits) - 1) << shift;
        return __uint_as_float((word & mask) | base) - __uint_as_float(base);
    }
    __device__ __forceinline__ float sharedWeight(float coeff, int j) const {
        float a = __shfl_sync(0xffffffff, coeff, j);
        float b = __shfl_sync(0xffffffff, coeff, j + 8);
        return a * float(quant(j)) - b;
    }
};
template <int Type, int Count, bool WarpScales, bool ReadVec, bool WriteVec, int Unroll = 1, int Mode = 0,
          int Finish = 0, bool VectorLoad = false>
__device__ __forceinline__ void dualProduct(B w, size_t stride, C x, F out, int row, int slot, int mate) {
    constexpr int bytes = Type == Q4K ? 144 : 176;
    int lane = threadIdx.x % 32;
    int ids[4] = {slot, mate & 255, (mate >> 8) & 255, (mate >> 16) & 255};
    float g[Count] = {}, u[Count] = {};
    w += row * 8 * bytes;
#pragma unroll Unroll
    for (int k = 0; k < 2048; k += 256, w += bytes) {
        PackedExpertTile<Type> gate(w, lane), up(w + stride, lane);
        // packInputs places lane L's four consecutive dot operands in one
        // aligned record. Load the record once and preserve the FP32 order.
        static_assert(!VectorLoad || ReadVec);
        [[maybe_unused]] float4 chunk[Count];
        [[maybe_unused]] float gs = 0, us = 0;
        if constexpr (Mode == 26) {
            gs = gate.laneScale(lane);
            us = up.laneScale(lane);
        } else if constexpr (Mode == 22) {
            gs = lane < 16 ? gate.coefficient(lane) : up.coefficient(lane);
        } else if constexpr (Mode >= 23 && Mode <= 27) {
            gs = lane < 16 ? gate.laneScale(lane) : up.laneScale(lane);
        } else if constexpr (Mode == 10 || Mode == 11) {
            // One coefficient per lane, split evenly between gate and up.
            gs = lane < 16 ? gate.coefficient(lane) : up.coefficient(lane);
        } else if constexpr (WarpScales) {
            gs = gate.coefficient(lane);
            us = up.coefficient(lane);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float a, b;
            if constexpr (Mode >= 22 && Mode <= 27) {
                float ag = __shfl_sync(0xffffffff, gs, j), bg = __shfl_sync(0xffffffff, gs, j + 8);
                float au = __shfl_sync(0xffffffff, Mode == 26 ? us : gs, j + (Mode == 26 ? 0 : 16));
                float bu = __shfl_sync(0xffffffff, Mode == 26 ? us : gs, j + (Mode == 26 ? 8 : 24));
                a = ag * (Mode == 27 ? float(gate.quant(j)) : gate.template laneQuant<Mode>(j)) - bg;
                b = au * (Mode == 27 ? float(up.quant(j)) : up.template laneQuant<Mode>(j)) - bu;
            } else if constexpr (Mode == 10 || Mode == 11) {
                float ag=__shfl_sync(0xffffffff,gs,j), bg=__shfl_sync(0xffffffff,gs,j+8);
                float au=__shfl_sync(0xffffffff,gs,j+16), bu=__shfl_sync(0xffffffff,gs,j+24);
                if constexpr(Mode == 10) {
                    a = ag * float(gate.quant(j)) - bg;
                    b = au * float(up.quant(j)) - bu;
                } else {
                    a = ag * (__uint_as_float(0x4b000000u | gate.quant(j))-8388608.f) - bg;
                    b = au * (__uint_as_float(0x4b000000u | up.quant(j))-8388608.f) - bu;
                }
            } else {
                a = WarpScales ? gate.sharedWeight(gs, j) : gate.template decode<Mode>(j);
                b = WarpScales ? up.sharedWeight(us, j) : up.template decode<Mode>(j);
            }
#pragma unroll
            for (int i = 0; i < Count; i++) {
                float value;
                if constexpr (VectorLoad) {
                    auto &v = chunk[i];
                    if (j % 4 == 0) {
                        C src = x + (ids[i] / 8) * 2048 + k + j * 32 + lane * 4;
                        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src) : "memory");
                    }
                    value = j%4 == 0 ? v.x : j%4 == 1 ? v.y : j%4 == 2 ? v.z : v.w;
                } else
                    value = routeValue<ReadVec>(x + (ids[i] / 8) * 2048, k, j, lane);
                g[i] += a * value;
                u[i] += b * value;
            }
        }
    }
    // Keep the XOR distances of warpSum. The two projections may either
    // finish independently, or use opposite half-warps and exchange once.
    if constexpr (Finish != 0) {
        static_assert(!WriteVec);
        constexpr bool joint = Finish == 2 || (Finish == 3 && Count == 1);
        // Three positions need four reduction slots, but only three
        // activation loads and multiply chains per weight.
        constexpr int Width = Count == 3 ? 4 : Count;
        constexpr int strideOut = (joint ? 16 : 32) / Width;
        float a,b;
        if constexpr (joint) {
            float sums[2*Width] = {};
#pragma unroll
            for(int i=0;i<Count;i++) {
                sums[i]=g[i];
                sums[Width+i]=u[i];
            }
            a=finishTile<2*Width>(sums,lane);
            b=__shfl_xor_sync(0xffffffff,a,16);
        } else {
            static_assert(Count == Width);
            a=finishTile<Count>(g,lane);
            b=finishTile<Count>(u,lane);
        }
#pragma unroll
        for(int i=0;i<Count;i++) {
            if(lane==i*strideOut && (i!=3 || ids[3]!=ids[2]))
                out[(ids[i]/8)*9216+(ids[i]%8)*512+row]=silu(a)*b;
        }
    } else {
#pragma unroll
        for (int i = 0; i < Count; i++) {
            float a = warpSum(g[i]), b = warpSum(u[i]);
            // The down warp consumes rows l, l+32, l+64 and l+96 as one float4.
            int dst = WriteVec ? (row & ~127) + (row & 31) * 4 + ((row & 127) >> 5) : row;
            if (!lane && (i != 3 || ids[3] != ids[2]))
                out[(ids[i] / 8) * 9216 + (ids[i] % 8) * 512 + dst] = silu(a) * b;
        }
    }
}
template <int Type, bool WarpScales = false, bool ReadVec = false, bool WriteVec = false>
__global__ void dualRoutes(Bank bank, B g, B u, C x, F out, const int *ids, const int *peer, int routes,
                           C packed = nullptr) {
    int slot = blockIdx.y, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (slot >= routes) {
        int t = slot - routes;
        float a = packedDot<2048, 512>(g, x + t * 2048, row);
        float b = packedDot<2048, 512>(u, x + t * 2048, row);
        if (!(threadIdx.x & 31))
            out[t * 9216 + 4096 + row] = silu(a) * b;
        return;
    }
    int mate = peer[slot];
    if (mate < 0)
        return;
    B w = bank.base + size_t(ids[slot]) * bank.gate;
    size_t stride = bank.offset(1, bank.slots);
    if constexpr (ReadVec)
        x = packed;
    if (mate == slot)
        dualProduct<Type, 1, WarpScales, ReadVec, WriteVec>(w, stride, x, out, row, slot, mate);
    else if (mate < 256)
        dualProduct<Type, 2, WarpScales, ReadVec, WriteVec>(w, stride, x, out, row, slot, mate);
    else
        dualProduct<Type, 4, WarpScales, ReadVec, WriteVec>(w, stride, x, out, row, slot, mate);
}

#include "shared_batch.cuh"

// For the conventional packed layout use the selected CTA register budget.
// Retain the original scalar, pair and quad reduction order.
template<int Type,int Threads,int Blocks,int Unroll,int Mode,int Group=1,int Order=0,int SharedUnroll=4,
         int Finish=0, int Triple=0, bool PackedInput=false, bool PairsOnly=false, bool VectorLoad=false>
__global__ void __launch_bounds__(Threads,Blocks) tiledGate(Bank bank, B g, B u, C x, F out,
                                                              const int *ids, const int *peer, int routes) {
    static_assert(!PackedInput || Group > 1);
#ifdef Q4_STRIPED_GATE
    // Replay only. Each z slice visits every route before the next row band.
    int slot = sharedSlot<Group,Order % 10>(routes);
    int tile = Order >= 10 ? blockIdx.z * gridDim.x + blockIdx.x : blockIdx.x;
    int row = tile * (Threads / 32) + threadIdx.x / 32;
#else
    int slot = sharedSlot<Group,Order>(routes), row = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
#endif
    if (slot >= routes) {
        if constexpr (Group > 1) {
            int first = (slot - routes) * Group, tokens = routes / 8;
            float a[Group] = {}, b[Group] = {};
            sharedBatchDot<2048,512,2048,Group,SharedUnroll,PackedInput>(g,x,row,first,tokens,a);
            sharedBatchDot<2048,512,2048,Group,SharedUnroll,PackedInput>(u,x,row,first,tokens,b);
#pragma unroll
            for (int i=0; i<Group; ++i)
                if (!(threadIdx.x & 31) && first+i < tokens)
                    out[(first+i)*9216 + 4096 + row] = silu(a[i])*b[i];
            return;
        }
        int t = slot - routes;
        float a = packedDot<2048, 512>(g, x + t * 2048, row);
        float b = packedDot<2048, 512>(u, x + t * 2048, row);
        if (!(threadIdx.x & 31))
            out[t * 9216 + 4096 + row] = silu(a) * b;
        return;
    }
    int mate = peer[slot];
    if (mate < 0) return;
    B w = bank.base + size_t(ids[slot]) * bank.gate;
    size_t stride = bank.offset(1, bank.slots);
    if (mate == slot)
        dualProduct<Type,1,false,PackedInput,false,Unroll,Mode,Finish,VectorLoad>(w,stride,x,out,row,slot,mate);
    else if (PairsOnly || mate < 256)
        dualProduct<Type,2,false,PackedInput,false,Unroll,Mode,Finish,VectorLoad>(w,stride,x,out,row,slot,mate);
    else if (Triple == 1 || (Triple == 2 && ((mate >> 8) & 255) == (mate >> 16)))
        dualProduct<Type,3,false,PackedInput,false,Unroll,Mode,Finish,VectorLoad>(w,stride,x,out,row,slot,mate);
    else
        dualProduct<Type,4,false,PackedInput,false,Unroll,Mode,Finish,VectorLoad>(w,stride,x,out,row,slot,mate);
}



// One gate/up pair per warp for a single token. Keep each dot product
// and warp reduction in its original order. No pairing metadata needed.
template<int Type,int Threads,int Blocks,int Unroll,int Mode>
__global__ void __launch_bounds__(Threads,Blocks) singleGate(Bank bank, B g, B u, C x, F out,
                                                             const int *ids) {
    int index = (blockIdx.x * Threads + threadIdx.x) >> 5;
    int slot = index >> 9, row = index & 511;
    if (slot == 8) {
        float a = packedDot<2048,512>(g,x,row);
        float b = packedDot<2048,512>(u,x,row);
        if (!(threadIdx.x & 31))
            out[index] = silu(a)*b;
        return;
    }
    B w = bank.base + size_t(ids[slot]) * bank.gate;
    dualProduct<Type,1,false,false,false,Unroll,Mode>(w,bank.offset(1,bank.slots),x,out,row,slot,slot);
}
