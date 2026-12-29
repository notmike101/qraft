#pragma once
#include "linear.cuh"
#include "signed_six.cuh"
// Group routed rows once per layer. Ordering of slots in a tile is irrelevant
// because the scatter destination is the original (token, rank) pair.
constexpr int Group = 8;
struct Tile {
    int expert, offset, size;
};
template<int Capacity> struct RouteGroups {
    // At most Capacity + 96 regular tiles. The complete list, including
    // at most one partial tile per expert, fits in Capacity + 256 entries.
    static constexpr int capacity = Capacity;
    static constexpr int last = Capacity + 255;
    static constexpr int longRows = 2 * (Capacity + 96);
    int count[256], rows[256][Capacity];
    Tile list[last + 1];
    int used, shortCount;
};
using Groups = RouteGroups<512>;
using FourGroups = RouteGroups<1024>;

template<class G> __global__ void distribute(G *g, const int *ids, int pairs) {
    int i = threadIdx.x + blockIdx.x * 256;
    if (i < pairs) {
        int e = ids[i];
        g->rows[e][atomicAdd(&g->count[e], 1)] = i;
    }
}
__global__ void schedule(Groups *g) {
    int e = threadIdx.x, n = g->count[e];
    __shared__ int cursor;
    if (!e)
        cursor = 0;
    __syncthreads();
    int dest = atomicAdd(&cursor, (n + Group - 1) / Group);
    for (int i = 0; i < n; i += Group)
        g->list[dest++] = {e, i, min(Group, n - i)};
    __syncthreads();
    if (!e)
        g->used = cursor;
}
// Small tails grow backwards, so both lists fit in Capacity + 256
// entries. At most one partial tile per expert. Long tiles waste at most
// 3 routes each, hence at most batch + (256 * 3 / 8) entries.
template<class G> __global__ void scheduleTails(G *g) {
    int e = threadIdx.x, n = g->count[e];
    __shared__ int full, shortTiles;
    if (!e)
        full = shortTiles = 0;
    __syncthreads();
    int wide = (n + 3) / 8;
    if (wide) {
        int p = atomicAdd(&full, wide);
        for (int j = 0; j < wide; ++j)
            g->list[p + j] = {e, 8 * j, min(8, n - 8 * j)};
    }
    if (n > 8 * wide)
        g->list[G::last - atomicAdd(&shortTiles, 1)] = {e, 8 * wide, n - 8 * wide};
    __syncthreads();
    if (!e) {
        g->used = full;
        g->shortCount = shortTiles;
    }
}
template <int T> __device__ inline float kWeight(B p, int j, int l) {
    if constexpr (T == Q6K) {
        int lo = (p[64 * (j / 4) + 32 * (j % 2) + l] >> (4 * ((j / 2) % 2))) & 15;
        int hi = (p[128 + 32 * (j / 4) + l] >> (2 * (j % 4))) & 3;
        int sc = ((const signed char *)p)[192 + j * 2 + l / 16];
        return hf(p + 208) * (sc * (lo + hi * 16 - 32));
    } else {
        constexpr int extra = T == Q5K ? 32 : 0;
        int q = (p[16 + extra + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15;
        if constexpr (T == Q5K)
            q += ((p[16 + l] >> j) & 1) * 16;
        return hf(p) * (scale(p + 4, j) * q) - hf(p + 2) * minimum(p + 4, j);
    }
}
template <int T>
__global__ void grouped(const Groups *g, B weights, C x, F y, int n, int m, int bytes, bool down) {
    if (blockIdx.y >= g->used)
        return;
    Tile tile = g->list[blockIdx.y];
    int row = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32;
    int slots[Group];
    float sums[Group] = {};
#pragma unroll
    for (int i = 0; i < Group; i++)
        slots[i] = i < tile.size ? g->rows[tile.expert][tile.offset + i] : 0;
    B w = weights + size_t(tile.expert * m + row) * bytes;
    for (int k = 0; k < n; k += 256, w += T == Q4K ? 144 : T == Q5K ? 176 : 210) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float a = kWeight<T>(w, j, l);
#pragma unroll
            for (int i = 0; i < Group; i++) {
                int src = down ? slots[i] : slots[i] / 8;
                if (i < tile.size) {
                    float v = x[src * n + k + 32 * j + l];
                    // Q6_K baseline multiplies the activation by the superblock
                    // scale first. Keep that rounding point for exact comparisons.
                    if constexpr (T == Q6K) {
                        int lo = (w[64 * (j / 4) + 32 * (j % 2) + l] >> (4 * ((j / 2) % 2))) & 15;
                        int hi = (w[128 + 32 * (j / 4) + l] >> (2 * (j % 4))) & 3;
                        int sc = ((const signed char *)w)[192 + j * 2 + l / 16];
                        sums[i] += v * hf(w + 208) * (sc * (lo + hi * 16 - 32));
                    } else
                        sums[i] += v * a;
                }
            }
        }
    }
    for (int i = 0; i < tile.size; i++) {
        float a = warpSum(sums[i]);
        if (!l)
            y[slots[i] * m + row] = a;
    }
}
#include "scatter.cuh"
// Layout for expert down projections. The first 352 long tiles take
// two float4 rows each. At most 256 short tails need one row each.
// 960 * 512 * 4 floats fit in Scratch::x at both supported batch sizes.
constexpr int LongDownRows = 2 * (256 + 96);

constexpr int WindowLongRows = Groups::longRows;
template <bool ByTile, int LongRows = LongDownRows, class G = Groups>
__global__ void activateDown(const G *g, C gate, C up, float4 *dst) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int group = blockIdx.y;
    float v[4];
    if constexpr (ByTile) {
        bool tail = group >= LongRows;
        int index = tail ? group - LongRows : group / 2;
        if (index >= (tail ? g->shortCount : g->used))
            return;
        Tile tile = g->list[tail ? G::last - index : index];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int pos = (tail ? 0 : 4 * (group % 2)) + i;
            int slot = pos < tile.size ? g->rows[tile.expert][tile.offset + pos] : 0;
            int k = slot * 512 + col;
            v[i] = silu(gate[k]) * up[k];
        }
    } else {
        int base = group * 2048 + (col / 32) * 128 + col % 32;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] = silu(gate[base + 32*i]) * up[base + 32*i];
    }
    dst[group * 512 + col] = make_float4(v[0], v[1], v[2], v[3]);
}

// At a permuted stage, the partner's upper registers hold the matching
// routes. Keep the lower lane's term first, including in upper lanes.
template<int Bits, int D=16>
__device__ __forceinline__ float reduceRoutes(float (&partial)[32], int lane) {
    if constexpr (!Bits) {
        return reduceScatter<D>(partial,lane);
    } else {
#pragma unroll
        for (int j=0;j<D;j++) {
            float peer = __shfl_xor_sync(0xffffffff,partial[j+D],D);
            partial[j] = (lane & D) ? peer + partial[j] : partial[j] + peer;
        }
        return reduceRoutes<Bits-1,D/2>(partial,lane);
    }
}

// Warp computes an R-by-Width expert tile. Input rows are gathered once
// per tile and reused for R adjacent output channels. Tail slots use a
// valid input address and never scatter, avoiding divergence in the dot.
template <int T, int R, bool Header = false, int Width = Group, bool Scatter = false, int Minimum = 1,
          bool Short = false, bool Vector = false, int Packed = 0, int Shape=0, int Decode=0,
          bool Zipped = false, bool Pair = false, int Threads = 128, class G = Groups, bool Indexed = false,
          int RouteBits = 0>
__device__ __forceinline__ void expertProduct(const G *g, B weights, C x, F y, int n, int m,
                                               int bytes, bool down, unsigned index = 0) {
    static_assert(!Indexed || Pair);
    static_assert(RouteBits==0 || RouteBits==1 || RouteBits==3);
    static_assert(!RouteBits || (Indexed && Zipped && R==4 && Width==16 && Scatter));
    static_assert(Packed == 0 || (Packed == 3 && T == Q6K) || (Header && T != Q6K && (Packed == 1 || Packed == 2)));
    if constexpr (Shape) {
        static_assert(Shape==512 || Shape==2048);
        n=Shape;
        m=Shape==512 ? 2048 : 512;
        down=Shape==512;
        bytes=(Shape/256)*(T==Q4K ? 144 : T==Q5K ? 176 : 210);
    }
    unsigned tileIndex = Indexed ? index : blockIdx.y;
    if (tileIndex >= (Short ? g->shortCount : g->used))
        return;
    Tile tile = g->list[Short ? G::last - tileIndex : tileIndex];
    if constexpr (!Short && (Minimum > 1 || Width < Group)) {
        if (tile.size < Minimum || tile.size > Width)
            return;
    }
    if constexpr (Pair) {
        static_assert(Zipped && !Short && (Width == 8 || Width == 16 || (Indexed && Width == 32))
                      && Scatter && Shape == 512);
        int remaining = g->count[tile.expert] - tile.offset;
        if constexpr (Width==32) {
            if (tile.offset%32 || remaining<29)
                return;
        } else if (tile.offset % 16 || ((remaining >= 13) != (Width == 16)))
            return;
        tile.size = min(remaining, Width);
    }
    int row = R * (blockIdx.x * (Threads / 32) + threadIdx.x / 32), lane = threadIdx.x % 32;
    int slots[Width];
    [[maybe_unused]] int offsets[Width];
    float sums[R][Width] = {};
#pragma unroll
    for (int i = 0; i < Width; i++) {
        slots[i] = i < tile.size ? g->rows[tile.expert][tile.offset + i] : 0;
        offsets[i] = (down ? slots[i] : slots[i] / 8) * n + lane;
    }
    B w = weights + size_t(tile.expert * m + row) * bytes;
    for (int k = 0; k < n; k += 256, w += T == Q4K ? 144 : T == Q5K ? 176 : 210) {
        [[maybe_unused]] unsigned sc[R][2], mn[R][2], hi[R], codes[R];
        [[maybe_unused]] float delta[R], minimum[R];
        if constexpr (Header && T != Q6K) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                B p = w + r * bytes;
                uint4 h = *(const uint4 *)p;
                delta[r] = __half2float(__ushort_as_half(h.x & 65535));
                minimum[r] = __half2float(__ushort_as_half(h.x >> 16));
                sc[r][0] = h.y & 0x3f3f3f3fu;
                sc[r][1] = (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u);
                mn[r][0] = h.z & 0x3f3f3f3fu;
                mn[r][1] = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u);
                hi[r] = T == Q5K ? p[16 + lane] : 0;
                if constexpr (Packed) {
                    static_assert(T == Q4K || T == Q5K);
                    codes[r] = reinterpret_cast<const unsigned *>(p + (T == Q4K ? 16 : 48))[lane];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float a[R];
            [[maybe_unused]] float d[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                [[maybe_unused]] B p = w + r * bytes;
                if constexpr (Packed == 3) {
                    // Decode layout packs 16 output rows (two blocks each).
                    // R divides 16. A warp never crosses this tile boundary.
                    B tileBase = weights + (size_t(tile.expert) * 128 + row / 16) * (32 * 210);
                    int block = ((row + r) & 15) * 2 + k / 256;
                    unsigned q = ((const unsigned *)tileBase)[block * 32 + lane];
                    unsigned top = ((const unsigned short *)(tileBase + 128 * 32))[block * 32 + lane];
                    uint2 scales = ((const uint2 *)(tileBase + 192 * 32))[block * 2 + lane / 16];
                    int shift = 16 * (j / 4) + 8 * (j % 2) + 4 * ((j / 2) % 2);
                    int lo = (q >> shift) & 15;
                    int hi = (top >> (j * 2)) & 3;
                    int sc = (signed char)((j < 4 ? scales.x : scales.y) >> (8 * (j % 4)));
                    [[maybe_unused]] int prod = sc * (lo + hi * 16 - 32);
                    if constexpr (Decode >= 3)
                        a[r] = sixValue<Decode-3>(q,top,scales,j);
                    else if constexpr (Decode == 2)
                        a[r] = __uint_as_float(0x4b400000u + unsigned(prod)) - 12582912.f;
                    else
                        a[r] = float(prod);
                    d[r] = hf(tileBase + 208 * 32 + 2 * block);
                } else if constexpr (T == Q6K) {
                    int lo = (p[64 * (j / 4) + 32 * (j % 2) + lane] >> (4 * ((j / 2) % 2))) & 15;
                    int hi = (p[128 + 32 * (j / 4) + lane] >> (2 * (j % 4))) & 3;
                    int sc = ((const signed char *)p)[192 + j * 2 + lane / 16];
                    a[r] = float(sc * (lo + hi * 16 - 32));
                    d[r] = hf(p + 208);
                } else if constexpr (Header) {
                    unsigned q;
                    if constexpr (Packed == 2 && T == Q5K) {
                        q = j < 6    ? ((codes[r] >> (j * 5)) & 31)
                            : j == 6 ? (codes[r] >> 30) | ((hi[r] & 7) << 2)
                                     : hi[r] >> 3;
                    } else {
                        if constexpr (Packed)
                            q = (codes[r] >> (j * 4)) & 15;
                        else
                            q = (p[(T == Q4K ? 16 : 48) + j / 2 * 32 + lane] >> (4 * (j % 2))) & 15;
                        q |= ((hi[r] >> j) & 1) << 4;
                    }
                    int s = (sc[r][j / 4] >> (8 * (j % 4))) & 63;
                    int b = (mn[r][j / 4] >> (8 * (j % 4))) & 63;
                    if constexpr (Decode) {
                        s = __byte_perm(sc[r][j / 4],0u,0x4440u + j%4);
                        b = __byte_perm(mn[r][j / 4],0u,0x4440u + j%4);
                    }
                    // q*s <= 31*63. Adding it to the mantissa at 2^23
                    // and subtracting 2^23 converts this integer exactly.
                    if constexpr (Decode == 2) {
                        float prod = __uint_as_float(0x4b000000u + unsigned(s)*q) - 8388608.f;
                        a[r] = delta[r] * prod - minimum[r] * b;
                    } else
                        a[r] = delta[r] * (s * int(q)) - minimum[r] * b;
                } else
                    a[r] = kWeight<T>(p, j, lane);
            }
            [[maybe_unused]] float inputs[Width];
            if constexpr (Zipped) {
                static_assert(!Vector && Shape == 512 && (Width == (Short ? 4 : 8) || Pair));
#pragma unroll
                for (int p = 0; p < Width / 4; ++p) {
                    // Exchange the two float4 groups inside each eight-route tile
                    // in the upper half warp. No producer or list permutation.
                    int group = Short ? LongDownRows + tileIndex : 2 * tileIndex + p;
                    if constexpr (RouteBits==1)
                        group ^= lane >> 4;
                    float4 a4 = reinterpret_cast<const float4 *>(x)[group * 512 + k + 32 * j + lane];
                    inputs[4*p] = a4.x;
                    inputs[4*p+1] = a4.y;
                    inputs[4*p+2] = a4.z;
                    inputs[4*p+3] = a4.w;
                }
            }
#pragma unroll
            for (int i = 0; i < Width; i++) {
                float v;
                if constexpr (Zipped)
                    v = inputs[i];
                else if constexpr (Vector) {
                    int group = (offsets[i] - lane + k) / 4 + (j / 4) * 32 + lane;
                    float4 part = ((const float4 *)x)[group];
                    v = j % 4 == 0 ? part.x : j % 4 == 1 ? part.y : j % 4 == 2 ? part.z : part.w;
                } else
                    v = x[offsets[i] + k + 32 * j];
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if constexpr (T == Q6K)
                        sums[r][i] += v * d[r] * a[r];
                    else
                        sums[r][i] += v * a[r];
                }
            }
        }
    }
    if constexpr (Scatter) {
        static_assert(R * Width % 32 == 0 && 32 % R == 0);
#pragma unroll
        for (int base = 0; base < Width; base += 32 / R) {
            float partial[32];
#pragma unroll
            for (int j = 0; j < 32; ++j)
                partial[j] = sums[j % R][base + j / R];
            float z;
            if constexpr (RouteBits)
                z = reduceRoutes<RouteBits>(partial,lane);
            else
                z = reduceScatter<16>(partial,lane);
            int i = base + lane / R;
            if (i < tile.size) {
                int id = g->rows[tile.expert][tile.offset + i];
                y[id * m + row + (lane % R)] = z;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int i = 0; i < Width; i++) {
                float z = warpSum(sums[r][i]);
                if (!lane && i < tile.size)
                    y[slots[i] * m + row + r] = z;
            }
        }
    }
}
template <int T, int R, bool Header = false, int Width = Group, bool Scatter = false, int Minimum = 1,
          bool Short = false, bool Vector = false, int Packed = 0, int Shape=0, int Decode=0,
          bool Zipped = false, class G = Groups>
__global__ void matrixExpert(const G *g, B weights, C x, F y, int n, int m, int bytes, bool down) {
    expertProduct<T,R,Header,Width,Scatter,Minimum,Short,Vector,Packed,Shape,Decode,Zipped>(
        g,weights,x,y,n,m,bytes,down);
}
// The final tile for an expert frequently contains only 1-4 routes.
// Predicate whole CTAs by tile size so the narrow kernel can use a
// separate register budget. Every route is written exactly once.
template <int Type, bool Tiny = false>
inline void launchTails(cudaStream_t s, const Groups *groups, B w, C x, F y, int n, int m, int bytes, bool down,
                        int batch) {
    constexpr bool Header = Type != Q6K;
    dim3 grid(m / 16, batch + 256);
    matrixExpert<Type, 4, Header, 8, true, 5><<<grid, 128, 0, s>>>(groups, w, x, y, n, m, bytes, down);
    matrixExpert<Type, 4, Header, 4, false, Tiny ? 3 : 1>
        <<<grid, 128, 0, s>>>(groups, w, x, y, n, m, bytes, down);
    if constexpr (Tiny)
        matrixExpert<Type, 4, Header, 2, false, 1><<<grid, 128, 0, s>>>(groups, w, x, y, n, m, bytes, down);
}
template <int Type, bool MoreRows = false, int Packed = 0, int Shape=0, int Decode=0, class G = Groups>
inline void launchSplit(cudaStream_t s, const G *groups, B w, C x, F y, int n, int m, int bytes, bool down,
                        int batch) {
    constexpr bool Header = Type != Q6K;
    matrixExpert<Type, 4, Header, 8, true, 1, false, false, Packed, Shape, Decode>
        <<<dim3(m / 16, batch + 96), 128, 0, s>>>(groups, w, x, y, n, m, bytes, down);
    if constexpr (MoreRows)
        matrixExpert<Type, 8, Header, 4, true, 1, true, false, Packed, Shape, Decode>
            <<<dim3(m / 32, 256), 128, 0, s>>>(groups, w, x, y, n, m, bytes, down);
    else
        matrixExpert<Type, 4, Header, 4, false, 1, true, false, Packed, Shape, Decode>
            <<<dim3(m / 16, 256), 128, 0, s>>>(groups, w, x, y, n, m, bytes, down);
}
// Use the same two scatter lists for the zipped activations and both products.
// The caller has checked the packed layout, signed Q6 codes and scratch size.
template <int Type, class G>
inline void launchActivatedDown(cudaStream_t s, const G *groups, B w, C x, F y, int batch) {
    static_assert(Type == Q5K || Type == Q6K);
    constexpr int pack = Type == Q5K ? 2 : 3, bytes = Type == Q5K ? 352 : 420;
    constexpr int rows = Type == Q5K ? 8 : 4, mode = Type == Q5K ? 2 : 5;
    C tail = x;
    if (batch >= 512)
        tail += (G::longRows - LongDownRows) * 512 * 4;
    matrixExpert<Type, rows, Type == Q5K, 8, true, 1, false, false, pack, 512, mode, true>
        <<<dim3(512 / rows, batch + 96), 128, 0, s>>>(groups, w, x, y, 512, 2048, bytes, true);
    matrixExpert<Type, 8, Type == Q5K, 4, true, 1, true, false, pack, 512, mode, true>
        <<<dim3(64, 256), 128, 0, s>>>(groups, w, tail, y, 512, 2048, bytes, true);
}
template <int Type, class G>
inline void launchZippedDown(cudaStream_t s, const G *groups, B w, C gate, C up, F x, F y, int batch) {
    auto *dst = reinterpret_cast<float4 *>(x);
    if (batch >= 512)
        activateDown<true,G::longRows><<<dim3(2, G::longRows + 256), 256, 0, s>>>(groups,gate,up,dst);
    else
        activateDown<true><<<dim3(2, LongDownRows + 256), 256, 0, s>>>(groups,gate,up,dst);
    launchActivatedDown<Type>(s,groups,w,x,y,batch);
}
#include "routed_tiles.cuh"
inline void launchGrouped(cudaStream_t s, Groups *groups, const Tensor &a, C x, F y, int b, bool down,
                          bool hostPacked = false, bool hostSix = false, bool signedSix = false) {
    int n = a.cols, m = a.rows, bytes = int(rowBytes(a.type, n));
    if (prefill.splitTiles) {
        if (prefill.promptExperts && hostPacked && (a.type==Q4K || a.type==Q5K) &&
            ((down && n==512 && m==2048) || (!down && n==2048 && m==512))) {
            if (prefill.wideQ4 && a.type == Q4K && !down && (b == 256 || b == 240)) {
                // Use the wider tile only for packed 2048 -> 512 products.
                // The opposing tail list and its 1-4 route kernel stay unchanged.
                routedTile<Q4K, 8, 2, false><<<dim3(16, b + 96), 128, 0, s>>>(groups, a.gpu, x, y);
                matrixExpert<Q4K, 8, true, 4, true, 1, true, false, 1, 2048, 2>
                    <<<dim3(16, 256), 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, false);
            } else if (a.type == Q4K && !down)
                launchSplit<Q4K,true,1,2048,2>(s,groups,a.gpu,x,y,n,m,bytes,down,b);
            else if (a.type == Q5K && !down)
                launchSplit<Q5K,true,2,2048,2>(s,groups,a.gpu,x,y,n,m,bytes,down,b);
            else if (a.type == Q5K)
                launchSplit<Q5K,true,2,512,2>(s,groups,a.gpu,x,y,n,m,bytes,down,b);
            else
                launchSplit<Q4K,true,1>(s,groups,a.gpu,x,y,n,m,bytes,down,b);
        } else if (hostSix && a.type == Q6K) {
            require(hostPacked && down && n == 512 && m == 2048, "packed six down tensor");
            if (signedSix) launchSplit<Q6K,true,3,512,3>(s,groups,a.gpu,x,y,n,m,bytes,down,b);
            else launchSplit<Q6K, true, 3>(s, groups, a.gpu, x, y, n, m, bytes, down, b);
        } else if (hostPacked && a.type == Q4K)
            launchSplit<Q4K, true, 1>(s, groups, a.gpu, x, y, n, m, bytes, down, b);
        else if (hostPacked && a.type == Q5K)
            launchSplit<Q5K, true, 2>(s, groups, a.gpu, x, y, n, m, bytes, down, b);
        else if (a.type == Q4K)
            launchSplit<Q4K, true>(s, groups, a.gpu, x, y, n, m, bytes, down, b);
        else if (a.type == Q5K)
            launchSplit<Q5K, true>(s, groups, a.gpu, x, y, n, m, bytes, down, b);
        else if (a.type == Q6K)
            launchSplit<Q6K, true>(s, groups, a.gpu, x, y, n, m, bytes, down, b);
        else
            throw std::runtime_error("split tile type");
        return;
    }
    if (prefill.tiles) {
        dim3 grid(m / 16, b + 256);
        if (prefill.scatter && a.type == Q4K)
            matrixExpert<Q4K, 4, true, 8, true><<<grid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);
        else if (prefill.scatter && a.type == Q5K)
            matrixExpert<Q5K, 4, true, 8, true><<<grid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);
        else if (prefill.scatter && a.type == Q6K)
            matrixExpert<Q6K, 4, false, 8, true><<<grid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);
        else if (a.type == Q4K)
            matrixExpert<Q4K, 4, true><<<grid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);
        else if (a.type == Q5K)
            matrixExpert<Q5K, 4, true><<<grid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);
        else if (a.type == Q6K)
            matrixExpert<Q6K, 4><<<grid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);
        else
            throw std::runtime_error("expert type");
        return;
    }
    if (prefill.expertMatrix) {
        dim3 tileGrid(m / 8, b + 256);
        if (a.type == Q4K)
            matrixExpert<Q4K, 2><<<tileGrid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);
        else if (a.type == Q5K)
            matrixExpert<Q5K, 2><<<tileGrid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);
        else if (a.type == Q6K)
            matrixExpert<Q6K, 2><<<tileGrid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);
        else
            throw std::runtime_error("expert type");
        return;
    }
    dim3 grid(m / 4, b + 256);
    switch (a.type) {
#define GCASE(T)                                                                                               \
    case T:                                                                                                    \
        grouped<T><<<grid, 128, 0, s>>>(groups, a.gpu, x, y, n, m, bytes, down);                               \
        break
        GCASE(Q4K);
        GCASE(Q5K);
        GCASE(Q6K);
#undef GCASE
    default:
        throw std::runtime_error("group type");
    }
}
