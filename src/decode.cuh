#pragma once
#include "residency.cuh"
#include "quad.cuh"
// Decode only. Preserve the single-warp partial sums of the target path.
// Each packed row has n/128 adjacent scale groups at the end of the plane.
template <int N, int M> __device__ __forceinline__ float packedDot(B w, C x, int row) {
    int lane = threadIdx.x & 31;
    B q = w + row * N;
    const uint2 *scales = (const uint2 *)(w + M * N) + row * (N / 128);
    float z = 0;
#pragma unroll 8
    for (int k = 0; k < N; k += 128) {
        char4 v = ((const char4 *)q)[k / 4 + lane];
        uint2 d = scales[k / 128];
        z += x[k + lane] * __half2float(__ushort_as_half(d.x & 65535)) * v.x;
        z += x[k + lane + 32] * __half2float(__ushort_as_half(d.x >> 16)) * v.y;
        z += x[k + lane + 64] * __half2float(__ushort_as_half(d.y & 65535)) * v.z;
        z += x[k + lane + 96] * __half2float(__ushort_as_half(d.y >> 16)) * v.w;
    }
    return warpSum(z);
}
// Specialize the 8192-wide projection for decode. Expose more independent
// weight reads while preserving the serial FMA chain in each lane.
template <int M> __global__ void wideDown(B w, C x, F low) {
    x += blockIdx.y * 8192;
    low += blockIdx.y * M;
    int row = blockIdx.x * 2 + threadIdx.x / 32;
    int l = threadIdx.x & 31;
    const char4 *q = (const char4 *)(w + row * 8192);
    const uint2 *d = (const uint2 *)(w + M * 8192) + row * 64;
    float sum = 0;
#pragma unroll 32
    for (int i = 0; i < 64; i++) {
        char4 z = q[i * 32 + l];
        uint2 u = d[i];
        C a = x + i * 128 + l;
        sum += a[0] * __half2float(__ushort_as_half(u.x & 65535)) * z.x;
        sum += a[32] * __half2float(__ushort_as_half(u.x >> 16)) * z.y;
        sum += a[64] * __half2float(__ushort_as_half(u.y & 65535)) * z.z;
        sum += a[96] * __half2float(__ushort_as_half(u.y >> 16)) * z.w;
    }
    sum = warpSum(sum);
    if (!l)
        low[row] = row < 256 ? silu(sum * .25f) : sum;
}
__global__ void injectNorm(F res, C value, C low, C weight, F y, B next = nullptr, unsigned *sink = nullptr) {
    // Optional independent CTAs read one word per sector of the long
    // mixer projection during normalization. The checksum is diagnostic.
    if (blockIdx.x >= 4) {
        int j = (blockIdx.x - 4) * 256 + threadIdx.x;
        unsigned v = j < 260 * 8192 * 17 / 16 / 32 ? __ldcg(((const unsigned *)next) + j * 8) : 0;
        unsigned x = __reduce_xor_sync(0xffffffff, v);
        if (!(threadIdx.x & 31))
            sink[j / 32] = x;
        return;
    }
    int base = blockIdx.x * 2048, i = threadIdx.x;
    float gate = 2.f * sig(.25f * low[256 + blockIdx.x]);
    float v[8], sum = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int j = i + k * 256;
        v[k] = res[base + j] + value[j] * gate;
        res[base + j] = v[k];
        sum += v[k] * v[k];
    }
    float r = rsqrtf(reduce(sum) / 2048 + 1e-6f);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int j = base + i + k * 256;
        y[j] = v[k] * r * weight[j];
    }
}
template <int M> __global__ void hcDown(B w, C x, F low) {
    int row = blockIdx.x * 2 + threadIdx.x / 32;
    float z = packedDot<8192, M>(w, x, row);
    if (!(threadIdx.x & 31))
        low[row] = row < 256 ? silu(z * .25f) : z;
}
// One CTA combines the four sigmoid gates of each feature.
__global__ void hcMix(B w, C low, C normalized, F y) {
    int i = blockIdx.x, c = threadIdx.x / 32;
    int row = c * 2048 + i;
    float z = packedDot<256, 8192>(w, low, row);
    __shared__ float gate[4];
    if (!(threadIdx.x & 31))
        gate[c] = sig(z);
    __syncthreads();
    if (!threadIdx.x) {
        float a = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            a += normalized[j * 2048 + i] * gate[j];
        y[i] = a * .25f;
    }
}
// Schedule the four gate dots independently, then retain the original
// branch order for the final accumulation. The affine input is read once.
template <int Warps, int Channels> __global__ void parallelMix(B w, C low, C normalized, F y) {
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    constexpr int Per = 4 / Warps;
    int i = blockIdx.x * Channels + warp / Warps;
    int first = (warp % Warps) * Per;
    float a[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
        a[j] = normalized[j * 2048 + i];
    float dot[Per] = {};
#pragma unroll
    for (int k = 0; k < 256; k += 128) {
        float x0 = low[k + lane], x1 = low[k + lane + 32], x2 = low[k + lane + 64], x3 = low[k + lane + 96];
#pragma unroll
        for (int c = 0; c < Per; c++) {
            int row = (first + c) * 2048 + i;
            char4 v = ((const char4 *)w)[row * 64 + k / 4 + lane];
            uint2 d = ((const uint2 *)(w + 8192 * 256))[row * 2 + k / 128];
            dot[c] += x0 * __half2float(__ushort_as_half(d.x & 65535)) * v.x;
            dot[c] += x1 * __half2float(__ushort_as_half(d.x >> 16)) * v.y;
            dot[c] += x2 * __half2float(__ushort_as_half(d.y & 65535)) * v.z;
            dot[c] += x3 * __half2float(__ushort_as_half(d.y >> 16)) * v.w;
        }
    }
    [[maybe_unused]] __shared__ float gates[Channels][4];
#pragma unroll
    for (int c = 0; c < Per; c++) {
        dot[c] = sig(warpSum(dot[c]));
        if constexpr (Warps > 1)
            if (!lane)
                gates[warp / Warps][first + c] = dot[c];
    }
    if constexpr (Warps > 1)
        __syncthreads();
    if (!lane && first == 0) {
        float sum = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if constexpr (Warps == 1)
                sum += a[c] * dot[c];
            else
                sum += a[c] * gates[warp / Warps][c];
        }
        y[i] = sum * .25f;
    }
}

// One warp owns the four branch gates for a single channel. This avoids
// a block-wide handoff and shares the same projection input across branches.
__global__ void mixWarp(B w, C low, C normalized, F y) {
    int i = blockIdx.x * 4 + threadIdx.x / 32;
    float a = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int row = i + j * 2048;
        float z = packedDot<256, 8192>(w, low, row);
        a += normalized[row] * sig(z);
    }
    if (!(threadIdx.x & 31))
        y[i] = a * .25f;
}
__global__ void compactDot(B gate, B shared, C x, F out, F scalar) {
    x += blockIdx.y * 2048;
    out += blockIdx.y * 256;
    scalar += blockIdx.y;
    int row = blockIdx.x * 2 + threadIdx.x / 32;
    if (row > 256)
        return;
    int lane = threadIdx.x & 31;
    float sum = 0;
    if (row == 256)
        sum = dot<F32>(shared, x, 2048);
    else {
        const __nv_bfloat16 *w = (const __nv_bfloat16 *)gate + row * 2048;
#pragma unroll 32
        for (int i = lane; i < 2048; i += 32)
            sum += x[i] * __bfloat162float(w[i]);
        sum = warpSum(sum);
    }
    if (!lane) {
        if (row == 256)
            *scalar = sum;
        else
            out[row] = sum;
    }
}
__global__ void routerDot(B gate, B shared, C x, F out, F scalar) {
    x += blockIdx.y * 2048;
    out += blockIdx.y * 256;
    scalar += blockIdx.y;
    int i = blockIdx.x * 2 + threadIdx.x / 32;
    if (i > 256)
        return;
    float z = dot<F32>(i == 256 ? shared : gate + i * 8192, x, 2048);
    if (!(threadIdx.x & 31)) {
        if (i == 256)
            *scalar = z;
        else
            out[i] = z;
    }
}
__global__ void routerPick(C logits, int *ids, F weights) {
    int i = threadIdx.x;
    __shared__ MaxPair partial[8], winner;
    MaxPair v{logits[i], i};
    for (int k = 0; k < 8; k++) {
        MaxPair z = warpBest(v);
        if (!(i & 31))
            partial[i / 32] = z;
        __syncthreads();
        if (i < 32) {
            z = warpBest(i < 8 ? partial[i] : MaxPair{-INFINITY, INT_MAX});
            if (!i) {
                winner = z;
                ids[k] = z.id;
                weights[k] = z.value;
            }
        }
        __syncthreads();
        if (i == winner.id)
            v.value = -INFINITY;
    }
    if (!i) {
        float peak = weights[0], sum = 0;
        for (int j = 0; j < 8; j++) {
            weights[j] = expf(weights[j] - peak);
            sum += weights[j];
        }
        for (int j = 0; j < 8; j++)
            weights[j] /= sum;
    }
}
// Vectorize the 12-byte superblock scale/min table instead of decoding
// each of the eight subgroups through separate byte loads.
template <int Type, int N, bool Layout = false, int U = 2, bool Planes = false, bool Codes = false,
          bool Pair = false, bool Vector = false>
__device__ __forceinline__ float directK(B w, C x, int row = 0, C other = nullptr, F second = nullptr) {
    float sum = 0;
    [[maybe_unused]] float aux = 0;
    int lane = threadIdx.x & 31;
    constexpr int bytes = Type == Q4K ? 144 : 176;
    int start = Planes ? row * (N / 256) : 0;
    B tile = w + (start / 32) * (32 * bytes);
#pragma unroll U
    for (int k = 0; k < N; k += 256, w += bytes) {
        int b = start % 32 + k / 256;
        uint4 h = Planes ? ((const uint4 *)(tile + 4096))[b] : *(const uint4 *)w;
        float d = __half2float(__ushort_as_half(h.x & 65535));
        float m = __half2float(__ushort_as_half(h.x >> 16));
        unsigned sc[2] = {h.y & 0x3f3f3f3fu, (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u)};
        unsigned mn[2] = {h.z & 0x3f3f3f3fu, ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u)};
        unsigned high = Type == Q5K ? (Planes ? tile[4608 + b * 32 + lane] : w[16 + lane]) : 0;
        B p = Planes ? tile + 128 * b : w + (Type == Q4K ? 16 : 48);
        unsigned words = Layout ? ((const unsigned *)p)[lane] : 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int low = Layout ? ((words >> (j * 4)) & 15) : ((p[32 * (j / 2) + lane] >> (4 * (j & 1))) & 15);
            int l = low | (((high >> j) & 1) << 4);
            if constexpr (Codes && Type == Q5K) {
                static_assert(Layout && !Planes);
                l = j < 6 ? (words >> (j * 5)) & 31 : j == 6 ? (words >> 30) | ((high & 7) << 2) : high >> 3;
            }
            int s = (sc[j / 4] >> (8 * (j % 4))) & 63, b = (mn[j / 4] >> (8 * (j % 4))) & 63;
            float weight = d * (s * l) - m * b;
            sum += routeValue<Vector>(x, k, j, lane) * weight;
            if constexpr (Pair)
                aux += routeValue<Vector>(other, k, j, lane) * weight;
        }
    }
    if constexpr (Pair)
        *second = warpSum(aux);
    return warpSum(sum);
}

#include "dual.cuh"
#include "row_down.cuh"
// The shared expert is guaranteed hot. Each CTA can reuse its exact
// Q8 codes and scales for four consecutive verification positions.
template <int N, int M, int Pitch>
__device__ __forceinline__ void sharedFour(B w, C x, int row, float (&sum)[4]) {
    int lane = threadIdx.x % 32;
    auto q = reinterpret_cast<const char4 *>(w + row * N);
    auto scales = reinterpret_cast<const uint2 *>(w + M * N) + row * (N / 128);
#pragma unroll 2
    for (int j = 0; j < N / 128; j++) {
        char4 z = q[j * 32 + lane];
        uint2 d = scales[j];
#pragma unroll
        for (int t = 0; t < 4; t++) {
            C a = x + t * Pitch + 128 * j + lane;
            sum[t] += a[0] * __half2float(__ushort_as_half(d.x & 65535)) * z.x;
            sum[t] += a[32] * __half2float(__ushort_as_half(d.x >> 16)) * z.y;
            sum[t] += a[64] * __half2float(__ushort_as_half(d.y & 65535)) * z.z;
            sum[t] += a[96] * __half2float(__ushort_as_half(d.y >> 16)) * z.w;
        }
    }
#pragma unroll
    for (int t = 0; t < 4; t++)
        sum[t] = warpSum(sum[t]);
}
// A CTA owns two output channels of a routed or shared expert. Reused
// weights feed two independent FP32 accumulators. Scatter by original
// token and rank so jointDown sees the same activation layout.
template <int Type, bool Vector = false, bool Quad = false, bool Codes = false, bool SharedGroup = false>
__global__ void pairedRoutes(Bank bank, B g, B u, C x, F out, const int *ids, const int *peer, int routes,
                             C packed = nullptr) {
    int slot = blockIdx.y;
    if constexpr (SharedGroup) {
        if (slot >= routes) {
            int t = (slot - routes) * 4, warp = threadIdx.x / 32;
            float sum[4] = {};
            sharedFour<2048, 512, 2048>((warp & 1) ? u : g, x + t * 2048, blockIdx.x * 2 + warp / 2, sum);
            __shared__ float pair[16];
            if (!(threadIdx.x & 31)) {
#pragma unroll
                for (int i = 0; i < 4; i++)
                    pair[4 * i + warp] = sum[i];
            }
            __syncthreads();
            if (threadIdx.x < 8) {
                int j = 2 * threadIdx.x;
                out[(t + threadIdx.x / 2) * 9216 + 4096 + 2 * blockIdx.x + (threadIdx.x & 1)] =
                    silu(pair[j]) * pair[j + 1];
            }
            return;
        }
    }
    int mate = slot < routes ? peer[slot] : slot;
    if (mate < 0)
        return;
    if constexpr (Quad)
        if (mate >= 256) {
            fourUp<Type, Codes>(bank, x, out, ids, slot, mate);
            return;
        }
    int t = slot < routes ? slot / 8 : slot - routes;
    int warp = threadIdx.x / 32, plane = warp % 2, row = 2 * blockIdx.x + warp / 2;
    float z, other = 0;
    if (slot >= routes)
        z = packedDot<2048, 512>(plane ? u : g, x + t * 2048, row);
    else {
        if constexpr (Vector)
            x = packed;
        B w = bank.base + bank.offset(plane, bank.slots) + size_t(ids[slot]) * bank.gate +
              row * (Type == Q4K ? 1152 : 1408);
        if (mate == slot)
            z = directK<Type, 2048, true, 4, false, Codes, false, Vector>(w, x + t * 2048);
        else
            z = directK<Type, 2048, true, 2, false, Codes, true, Vector>(w, x + t * 2048, 0,
                                                                         x + mate / 8 * 2048, &other);
    }
    __shared__ float a[8];
    if (!(threadIdx.x & 31)) {
        a[warp] = z;
        a[warp + 4] = other;
    }
    __syncthreads();
    if (threadIdx.x < 2) {
        int j = threadIdx.x * 2, c = blockIdx.x * 2 + threadIdx.x;
        out[t * 9216 + (slot < routes ? slot % 8 : 8) * 512 + c] = silu(a[j]) * a[j + 1];
        if (mate != slot)
            out[mate / 8 * 9216 + mate % 8 * 512 + c] = silu(a[j + 4]) * a[j + 5];
    }
}
// A shared expert is always separate. Only pair equal routed experts.
// Keep outputs unweighted until every original rank has been written.
template <int Type, bool Vector = false, bool Quad = false, bool Codes = false, bool SharedGroup = false,
          bool InPlace = false, int Group=1, int Order=0, int SharedUnroll=4>
__global__ void pairedDown(Bank bank, B shared, C x, F routed, F dense, const int *ids, const int *peer,
                           int routes, C packed = nullptr) {
    int slot = sharedSlot<Group,Order>(routes), row = blockIdx.x * 4 + threadIdx.x / 32;
    if (slot >= routes) {
        if constexpr (Group > 1) {
            static_assert(!SharedGroup);
            int first = (slot - routes) * Group, tokens = routes / 8;
            float sum[Group] = {};
            sharedBatchDot<512,2048,9216,Group,SharedUnroll>(shared,x+4096,row,first,tokens,sum);
#pragma unroll
            for (int i=0; i<Group; ++i)
                if (!(threadIdx.x & 31) && first+i < tokens)
                    dense[(first+i)*2048 + row] = sum[i];
            return;
        }
        if constexpr (SharedGroup) {
            int first = (slot - routes) * 4;
            float sum[4] = {};
            sharedFour<512, 2048, 9216>(shared, x + first * 9216 + 4096, row, sum);
            if (!(threadIdx.x & 31)) {
#pragma unroll
                for (int j = 0; j < 4; j++)
                    dense[(first + j) * 2048 + row] = sum[j];
            }
            return;
        }
        int t = slot - routes;
        float z = packedDot<512, 2048>(shared, x + t * 9216 + 4096, row);
        if (!(threadIdx.x & 31))
            dense[t * 2048 + row] = z;
        return;
    }
    int mate = peer[slot];
    if (mate < 0)
        return;
    B w = bank.base + bank.offset(2, bank.slots) + size_t(ids[slot]) * bank.down;
    if constexpr (Quad)
        if (mate >= 256) {
            fourDown<Type, Codes, InPlace>(w, x, routed, slot, mate, row);
            return;
        }
    C a = x + slot / 8 * 9216 + slot % 8 * 512;
    C b = x + mate / 8 * 9216 + mate % 8 * 512;
    static_assert(!InPlace || (Vector && Quad));
    if constexpr (Vector && !InPlace) {
        a = packed + slot * 512;
        b = packed + mate * 512;
    }
    float z, z2 = 0;
    if constexpr (Type == Q6K) {
        if (slot == mate)
            z = packedDownQ6<false, Vector>(w, a, row);
        else
            z = packedDownQ6<true, Vector>(w, a, row, b, &z2);
    } else {
        if (slot == mate)
            z = directK<Q5K, 512, true, 2, false, Codes, false, Vector>(w + row * 352, a);
        else
            z = directK<Q5K, 512, true, 2, false, Codes, true, Vector>(w + row * 352, a, 0, b, &z2);
    }
    if (!(threadIdx.x & 31)) {
        routed[slot * 2048 + row] = z;
        if (slot != mate)
            routed[mate * 2048 + row] = z2;
    }
}
// Share a grid across eight experts and the shared branch, using separate
// weight formats. Keep the original rank order in the combined output.
template <int Type, bool Direct = false>
__global__ void bankUp(Bank a, B gate, B up, C x, F out, const int *ids) {
    x += blockIdx.z * 2048;
    ids += blockIdx.z * 8;
    out += blockIdx.z * 9216;
    int i = blockIdx.x * 4 + threadIdx.x / 32, e = i / 512, row = i % 512, p = blockIdx.y;
    float z;
    if (e == 8)
        z = packedDot<2048, 512>(p ? up : gate, x, row);
    else {
        B w = a.base + a.offset(p, a.slots) + size_t(ids[e]) * a.gate + row * (Type == Q4K ? 1152 : 1408);
        if constexpr (Direct)
            z = directK<Type, 2048>(w, x);
        else
            z = dot<Type>(w, x, 2048);
    }
    if (!(threadIdx.x & 31))
        out[i + p * 4608] = z;
}
__global__ void bankAct(F temp) {
    temp += blockIdx.y * 9216;
    int i = threadIdx.x + blockIdx.x * 256;
    temp[i] = silu(temp[i]) * temp[i + 4608];
}
template <int Type, bool Direct = false, bool Layout = false, bool Planes = false>
__global__ void bankDown(Bank a, B w, C x, F out, F shared, const int *ids) {
    x += blockIdx.y * 9216;
    ids += blockIdx.y * 8;
    out += blockIdx.y * 16384;
    shared += blockIdx.y * 2048;
    int i = blockIdx.x * 4 + threadIdx.x / 32, e = i / 2048, row = i % 2048;
    if (e == 8) {
        float z = packedDot<512, 2048>(w, x + 4096, row);
        if (!(threadIdx.x & 31))
            shared[row] = z;
    } else {
        B p = a.base + a.offset(2, a.slots) + size_t(ids[e]) * a.down + row * (Type == Q5K ? 352 : 420);
        float z;
        if constexpr (Layout && Type == Q6K)
            z = packedDownQ6(p - row * 420, x + e * 512, row);
        else if constexpr (Direct && Type == Q5K)
            z = directK<Q5K, 512, Layout, 2, Planes>(Planes ? p - row * 352 : p, x + e * 512, row);
        else
            z = dot<Type>(p, x + e * 512, 512);
        if (!(threadIdx.x & 31))
            out[i] = z;
    }
}

// Each lane owns eight routers. Hardware warp reductions select one score
// and the lowest tied expert ID per round, with no block barrier per rank.
__global__ void warpRouter(C logits, int *ids, F weights) {
    selectRoutes(logits, ids, weights);
}
__global__ void outputProjection(B w, C x, F y) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    float z = packedDot<4096, 2048>(w, x, row);
    if (!(threadIdx.x & 31))
        y[row] = z;
}
// Bound the number of queued projection CTAs so index selection and KV
// transfers on the other stream can start before the projection tail.
template <int Passes = 1> __global__ void qkvProjection(B q, B k, B v, C x, F out, F keys, F values) {
    static_assert(2304 % Passes == 0);
#pragma unroll 1
    for (int pass = 0; pass < Passes; pass++) {
        int i = (blockIdx.x + pass * (2304 / Passes)) * 4 + threadIdx.x / 32;
        if (i < 8192) {
            float z = packedDot<2048, 8192>(q, x, i);
            if (!(threadIdx.x & 31))
                out[i] = z;
        } else {
            int j = i % 512;
            float z = packedDot<2048, 512>(i < 8704 ? k : v, x, j);
            if (!(threadIdx.x & 31))
                (i < 8704 ? keys : values)[j] = z;
        }
    }
}
__global__ void indexProjection(B k, B q, C x, F keys, F queries) {
    int row = blockIdx.x * 2 + threadIdx.x / 32;
    int j = row < 128 ? row : row - 128;
    const __nv_bfloat16 *p = (const __nv_bfloat16 *)(row < 128 ? k : q) + j * 2048;
    int l = threadIdx.x & 31;
    float sum = 0;
#pragma unroll 16
    for (int c = 0; c < 2048; c += 32)
        sum += x[c + l] * __bfloat162float(p[c + l]);
    sum = warpSum(sum);
    if (!l)
        (row < 128 ? keys : queries)[j] = sum;
}
// Divide up to four superblocks' scale pairs among the lanes. A product
// of a half scale, a six-bit scale and a five-bit code uses at most 22
// significand bits. Both multiplication orders are exact in binary32.
template <int T, int N, int Unroll> __device__ __forceinline__ float scaleWarp(B w, C x) {
    constexpr int bytes = T == Q4K ? 144 : 176;
    constexpr int G = N == 512 ? 2 : 4;
    int l = threadIdx.x % 32;
    float sum = 0;
#pragma unroll Unroll
    for (int k = 0; k < N; k += 256 * G, w += G * bytes) {
        uint4 h = *(const uint4 *)(w + ((l / 8) % G) * bytes);
        int shift = (l % 4) * 8;
        unsigned s = (h.y >> shift), m = (h.z >> shift), a = (h.w >> shift);
        float delta =
            __half2float(__ushort_as_half(h.x & 65535)) * int((l & 4) ? (a & 15) | ((s >> 2) & 48) : s & 63);
        float offset = __half2float(__ushort_as_half(h.x >> 16)) *
                       int((l & 4) ? ((a >> 4) & 15) | ((m >> 2) & 48) : m & 63);
#pragma unroll
        for (int g = 0; g < G; g++) {
            B p = w + g * bytes;
            unsigned low = ((const unsigned *)(p + bytes - 128))[l];
            unsigned high = T == Q5K ? p[16 + l] : 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float d = __shfl_sync(0xffffffff, delta, 8 * g + j);
                float b = __shfl_sync(0xffffffff, offset, 8 * g + j);
                int q = ((low >> (4 * j)) & 15) | (((high >> j) & 1) << 4);
                sum += x[k + g * 256 + j * 32 + l] * (d * q - b);
            }
        }
    }
    return warpSum(sum);
}
template <int Type, bool Layout = false, int U = 2, bool Planes = false, int Warps = 4, bool WarpScale = false,
          bool Codes = false, bool Interleave = false>
__global__ void upActivation(Bank a, B gate, B up, C x, F out, const int *ids) {
    int tile = blockIdx.x;
    if constexpr (Interleave) {
        // Visit 16 channel rows across all nine experts and tokens before
        // advancing. Preserve the router rank in the activation layout.
        static_assert(Warps == 4);
        int t = tile / 72;
        int group = blockIdx.y;
        x += t * 2048;
        ids += t * 8;
        out += t * 9216;
        tile = (tile / 8 % 9) * 256 + group * 8 + tile % 8;
    }
    int warp = threadIdx.x / 32, i = tile * (Warps / 2) + warp / 2;
    int e = i / 512, row = i % 512, plane = warp & 1;
    float z;
    if (e == 8)
        z = packedDot<2048, 512>(plane ? up : gate, x, row);
    else {
        B w = a.base + a.offset(plane, a.slots) + size_t(ids[e]) * a.gate + row * (Type == Q4K ? 1152 : 1408);
        if constexpr (WarpScale)
            z = scaleWarp<Type, 2048, U>(w, x);
        else
            z = directK<Type, 2048, Layout, U, Planes, Codes>(
                Planes ? w - row * (Type == Q4K ? 1152 : 1408) : w, x, row);
    }
    __shared__ float values[Warps];
    if (!(threadIdx.x & 31))
        values[warp] = z;
    __syncthreads();
    if (threadIdx.x < Warps / 2)
        out[tile * (Warps / 2) + threadIdx.x] = silu(values[threadIdx.x * 2]) * values[threadIdx.x * 2 + 1];
}
// Lossless Q6_K layout for the shared vocabulary projection. Each tile
// holds 64 independent rows. Low nibbles, high bits, scales and multipliers
// occupy four aligned planes and keep the original int8 scale values.
constexpr int HeadRows = 64, HeadBlocks = HeadRows * 8, HeadBytes = HeadBlocks * 210;
__global__ void packHead(B src, Byte *dest) {
    int block = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x & 31;
    B p = src + block * 210;
    Byte *tile = dest + (block / HeadBlocks) * HeadBytes;
    int b = block % HeadBlocks;
    ((uchar4 *)tile)[b * 32 + l] = make_uchar4(p[l], p[32 + l], p[64 + l], p[96 + l]);
    ((unsigned short *)(tile + 128 * HeadBlocks))[b * 32 + l] =
        unsigned(p[128 + l]) | (unsigned(p[160 + l]) << 8);
    if (l < 16)
        tile[192 * HeadBlocks + b * 16 + (l % 2) * 8 + l / 2] = p[192 + l];
    if (!l)
        ((half *)(tile + 208 * HeadBlocks))[b] = *(const half *)(p + 208);
}
template <int U, int T = 1, bool Vector = false, bool Subset = false>
__global__ void packedHead(B src, C x, F out, const int *rows = nullptr) {
    int index = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x & 31;
    int row = Subset && rows ? rows[index] : index;
    B tile = src + (row / HeadRows) * HeadBytes;
    float sum[T] = {};
#pragma unroll U
    for (int j = 0; j < 8; j++) {
        int b = (row % HeadRows) * 8 + j;
        unsigned q = ((const unsigned *)tile)[b * 32 + l];
        unsigned hi = ((const unsigned short *)(tile + 128 * HeadBlocks))[b * 32 + l];
        uint2 s = ((const uint2 *)(tile + 192 * HeadBlocks))[b * 2 + l / 16];
        float d = __half2float(((const half *)(tile + 208 * HeadBlocks))[b]);
        [[maybe_unused]] float4 input[T][2];
        if constexpr (Vector) {
#pragma unroll
            for (int r = 0; r < T; r++) {
#pragma unroll
                for (int g = 0; g < 2; g++)
                    input[r][g] = ((const float4 *)x)[r * 512 + j * 64 + g * 32 + l];
            }
        }
#pragma unroll
        for (int t = 0; t < 8; t++) {
            int lo = (q >> (16 * (t / 4) + 8 * (t % 2) + 4 * ((t / 2) % 2))) & 15;
            int sc = (signed char)((t < 4 ? s.x : s.y) >> (8 * (t % 4)));
            int quant = lo + 16 * ((hi >> (t * 2)) & 3) - 32;
#pragma unroll
            for (int r = 0; r < T; r++) {
                float v;
                if constexpr (Vector) {
                    auto a = input[r][t / 4];
                    v = t % 4 == 0 ? a.x : t % 4 == 1 ? a.y : t % 4 == 2 ? a.z : a.w;
                } else
                    v = x[r * 2048 + j * 256 + t * 32 + l];
                sum[r] += v * d * (sc * quant);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < T; r++) {
        float z = warpSum(sum[r]);
        if (!l)
            out[r * (Subset ? gridDim.x * 4 : 248320) + index] = z;
    }
}
__global__ void gdnInput(B w, B aux, C x, F y, F ba) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row < 12288) {
        float z = packedDot<2048, 12288>(w, x, row);
        if (!(threadIdx.x & 31))
            y[row] = z;
    } else {
        float z = packedDot<2048, 64>(aux, x, row - 12288);
        if (!(threadIdx.x & 31))
            ba[row - 12288] = z;
    }
}
// One warp per expert and output channel. Preserve shared first and
// then all eight routed values in descending router rank order.
template <int D, int Rows, bool WarpScale = false, bool Codes = false, bool Interleave = false, bool Signed = false>
__global__ void jointDown(Bank a, B w, C x, F y, const int *ids, C coeff, C sg) {
    int tile = blockIdx.x;
    if constexpr (Interleave) {
        int t = tile / 32;
        x += t * 9216;
        y += t * 2048;
        ids += t * 8;
        coeff += t * 8;
        sg += t;
        tile = blockIdx.y * 32 + tile % 32;
    }
    int warp = threadIdx.x / 32, e = warp / Rows, r = warp % Rows, row = tile * Rows + r;
    __shared__ float all[9][Rows];
    float z;
    if (e == 8)
        z = packedDot<512, 2048>(w, x + 4096, row);
    else {
        B base = a.base + a.offset(2, a.slots) + size_t(ids[e]) * a.down;
        if constexpr (D == Q6K)
            z = packedDownQ6<false,false,Signed>(base, x + e * 512, row);
        else if constexpr (WarpScale)
            z = scaleWarp<Q5K, 512, 1>(base + row * 352, x + e * 512);
        else
            z = directK<Q5K, 512, true, 2, false, Codes>(base + row * 352, x + e * 512);
    }
    if (!(threadIdx.x & 31))
        all[e][r] = z;
    __syncthreads();
    if (threadIdx.x < Rows) {
        int j = threadIdx.x;
        float s = sig(*sg) * all[8][j];
#pragma unroll
        for (int k = 0; k < 8; k++)
            s += coeff[k] * all[k][j];
        y[tile * Rows + j] = s;
    }
}
// Compute both gate and value in one warp. Keep independent sums, but read
// the input vector only once and avoid a block barrier before activation.
template <int Type, int U, int Warps> __global__ void pairUp(Bank a, B gate, B up, C x, F out, const int *ids) {
    int i = blockIdx.x * Warps + threadIdx.x / 32, l = threadIdx.x % 32;
    int e = i / 512, row = i % 512;
    float acc[2] = {};
    if (e == 8) {
        acc[0] = packedDot<2048, 512>(gate, x, row);
        acc[1] = packedDot<2048, 512>(up, x, row);
    } else {
        constexpr int bytes = Type == Q4K ? 144 : 176;
        B w = a.base + size_t(ids[e]) * a.gate + row * (bytes * 8);
#pragma unroll U
        for (int k = 0; k < 2048; k += 256, w += bytes) {
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; j++)
                v[j] = x[k + 32 * j + l];
#pragma unroll
            for (int plane = 0; plane < 2; plane++) {
                B p = w + a.offset(plane, a.slots);
                uint4 h = *(const uint4 *)p;
                float d = __half2float(__ushort_as_half(h.x & 65535));
                float m = __half2float(__ushort_as_half(h.x >> 16));
                unsigned sc[2] = {h.y & 0x3f3f3f3fu, (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u)};
                unsigned mn[2] = {h.z & 0x3f3f3f3fu, ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u)};
                unsigned high = Type == Q5K ? p[16 + l] : 0;
                unsigned bits = ((const unsigned *)(p + bytes - 128))[l];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    int q = ((bits >> (4 * j)) & 15) | (((high >> j) & 1) << 4);
                    int s = (sc[j / 4] >> (8 * (j % 4))) & 63, b = (mn[j / 4] >> (8 * (j % 4))) & 63;
                    acc[plane] += v[j] * (d * (s * q) - m * b);
                }
            }
        }
        acc[0] = warpSum(acc[0]);
        acc[1] = warpSum(acc[1]);
    }
    if (!l)
        out[i] = silu(acc[0]) * acc[1];
}
