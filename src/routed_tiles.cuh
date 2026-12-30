#pragma once

// Down consumes feature col in lane col % 32. Keep each eight-route
// tile inside its own two float4 groups.
__device__ __forceinline__ int foldedActivation(int group, int col, int lane) {
    group ^= (col >> 4) & 1;
    int component = (lane % 4) ^ ((col >> 2) & 3);
    return (group*512+col)*4+component;
}

// Use the same XOR tree for four-route tails, regular tiles or two adjacent
// regular tiles from one expert. The default path reads eight raw inputs.
template<int Type, int Rows, bool Bias, int Width, bool Zipped, bool Pair,
         int Threads, int Unroll, bool Cooperative, bool Joint, bool Fused = false,
         bool Indexed = false, class G, class Input, bool FoldStore = false, int InputFold = 0>
__device__ __forceinline__ void routedProduct(const G *groups, B weights, Input x, F y, int groupX,
                                               B up = nullptr, F out = nullptr, int index = 0) {
    static_assert(InputFold==0 || ((InputFold==1 || InputFold==2) && Fused && Indexed &&
                                   Zipped && Pair && Rows==4 && (Width==16 || Width==32)));
    static_assert(!FoldStore || (Fused && Indexed && Pair && Rows==4 && (Width==16 || Width==32)));
    constexpr bool wide = (Width==32 || (Width==24 && Rows==4)) && Fused && Indexed && Pair && Zipped && Rows<=4;
    static_assert(!Fused || (Joint && (Rows * Width <= 64 || wide)));
    // Preserve the original unsigned CUDA index for the legacy grids.
    // The compact lists store signed indices in the same type as Tile.
    using IndexType = std::conditional_t<Indexed || Fused,int,unsigned>;
    const IndexType tileIndex = Indexed ? IndexType(index) : IndexType(blockIdx.y);
    static_assert(!Joint || ((Rows >= 4 || wide) && Zipped));
    static_assert(!Joint || !Cooperative || (wide && Rows==4 && Width==32));
    constexpr int channels = Joint ? Rows/2 : Rows;
    constexpr bool raw = Type == Q6K
#ifdef QRAFT_DYNAMIC5S
                         || Type == IQ4XS
#endif
                         ;
    static_assert(Type == Q4K || Type == Q5K || (raw && !Cooperative));
    static_assert(Rows == 2 || Rows == 4 || Rows == 8);
    static_assert((Width == 4 || Width == 8 || Width == 16 || wide) && Rows * Width % 32 == 0);
    static_assert(!Pair || Width != 4);
    static_assert(Width != 16 || Pair);
    static_assert(!Cooperative || (Rows % 4 == 0 && Zipped));
    constexpr bool tail = Width == 4;
    constexpr int blockBytes = Type == Q4K ? 144 : Type == Q5K ? 176 : Type == IQ4XS ? 136 : 210, bytes = 8 * blockBytes;
    int lane = threadIdx.x % 32;
    if (!Indexed && tileIndex >= (tail ? groups->shortCount : groups->used))
        return;
    Tile tile = groups->list[tail ? G::last - tileIndex : tileIndex];
    if constexpr (Pair) {
        // scheduleTails places an expert's regular tiles in a contiguous range.
        // Only the last tile of an odd-length range uses the width-eight path.
        int remaining = groups->count[tile.expert] - tile.offset;
        if (!Indexed && (tile.offset % 16 || ((remaining >= 13) != (Width == 16))))
            return;
        tile.size = min(remaining, Width);
    }
    int row = channels * (Threads / 32 * groupX + threadIdx.x / 32);
    [[maybe_unused]] int src[Width];
#pragma unroll
    for (int i = 0; i < Width; ++i) {
        int slot = i < tile.size ? groups->rows[tile.expert][tile.offset + i] : 0;
        src[i] = (slot / 8) * 2048 + lane;
    }
    float sums[Width][Rows] = {};
#pragma unroll Unroll
    for (int k = 0; k < 8; ++k) {
        // A group of eight lanes can share one header. Each lane computes
        // one subblock's slope and minimum, as in the affineGate probe.
        [[maybe_unused]] float slopes[(Rows+3)/4], biases[(Rows+3)/4];
        if constexpr (Cooperative) {
#pragma unroll
            for (int t = 0; t < Rows/4; ++t) {
                // For the joint projection, lanes 0..15 decode the two gate
                // rows and 16..31 the two up rows. Row indices are bank-local.
                int channel = t*4 + lane/8;
                B bank = Joint && channel>=channels ? up : weights;
                int offset = Joint ? channel%channels : channel;
                B p = bank + ((tile.expert*512 + row + offset)*bytes + k*blockBytes);
                uint4 h = *reinterpret_cast<const uint4 *>(p);
                unsigned shift = 8 * (lane % 4);
                unsigned lo = h.y >> shift, mn = h.z >> shift, hi = h.w >> shift;
                unsigned sc = lane & 4 ? ((hi & 15) | ((lo >> 2) & 48)) : lo & 63;
                unsigned off = lane & 4 ? (((hi >> 4) & 15) | ((mn >> 2) & 48)) : mn & 63;
                slopes[t] = __half2float(__ushort_as_half(h.x & 65535)) * float(sc);
                biases[t] = __half2float(__ushort_as_half(h.x >> 16)) * float(off);
            }
        }
        [[maybe_unused]] float d[Rows], dm[Rows];
        [[maybe_unused]] unsigned scales[Rows][2], mins[Rows][2], q[Rows], high[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if constexpr (raw) continue;  // raw GGUF blocks, no affine header
            B bank = Joint && r >= channels ? up : weights;
            B p = bank + ((tile.expert * 512 + row + r%channels) * bytes + k * blockBytes);
            if constexpr (!Cooperative) {
                uint4 h = *reinterpret_cast<const uint4 *>(p);
                d[r] = __half2float(__ushort_as_half(h.x & 65535));
                dm[r] = __half2float(__ushort_as_half(h.x >> 16));
                scales[r][0] = h.y & 0x3f3f3f3fu;
                mins[r][0] = h.z & 0x3f3f3f3fu;
                scales[r][1] = (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u);
                mins[r][1] = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u);
            }
            q[r] = reinterpret_cast<const unsigned *>(p + (Type == Q4K ? 16 : 48))[lane];
            high[r] = Type == Q4K ? 0 : p[16 + lane];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (!std::is_pointer_v<Input>) {
                static_assert(wide && Rows==4);
                x.advance(k,j);
            }
            float w[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if constexpr (raw) {
                    B bank = Joint && r >= channels ? up : weights;
                    B p = bank + ((tile.expert*512 + row + r%channels)*bytes + k*blockBytes);
#ifdef QRAFT_DYNAMIC5S
                    if constexpr (Type == IQ4XS)
                        w[r] = iqXsWeight(p,j,lane);
                    else
#endif
                        w[r] = kWeight<Q6K>(p,j,lane);
                    continue;
                }
                unsigned code;
                if constexpr (Type == Q4K)
                    code = (q[r] >> (4*j)) & 15;
                else
                    code = j < 6 ? (q[r] >> (5*j)) & 31
                         : j == 6 ? (q[r] >> 30) | ((high[r] & 7) << 2) : high[r] >> 3;
                if constexpr (Cooperative) {
                    // d*scale*code is exact (at most 22 significant bits).
                    // Keep the single rounding at subtraction and the original FMA chain.
                    float v = Bias ? __uint_as_float(0x4b000000u | code) - 8388608.f : float(code);
                    float slope = __shfl_sync(0xffffffff, slopes[r/4], (r%4)*8+j);
                    float bias = __shfl_sync(0xffffffff, biases[r/4], (r%4)*8+j);
                    w[r] = __fmaf_rn(slope, v, -bias);
                } else {
                    unsigned scale = __byte_perm(scales[r][j/4], 0u, 0x4440u + j%4);
                    float v = __uint_as_float(0x4b000000u + scale*code) - 8388608.f;
                    float minCode;
                    if constexpr (Bias)
                        minCode = __uint_as_float(__byte_perm(mins[r][j/4], 0x4b000000u, 0x7650u + j%4)) - 8388608.f;
                    else
                        minCode = float(__byte_perm(mins[r][j/4], 0u, 0x4440u + j%4));
                    w[r] = d[r] * v - dm[r] * minCode;
                }
            }
#ifdef LIVE_GATE
            if constexpr (std::is_same_v<Input,const float4 *>) {
                static_assert(wide && Rows==4 && Width==32);
#pragma unroll
                for (int i=0; i<Width/4; ++i) {
                    float4 v = x[(2*tileIndex+i)*2048+k*256+j*32+lane];
#pragma unroll
                    for (int r=0; r<Rows; ++r) {
                        sums[4*i][r] += v.x*w[r];
                        sums[4*i+1][r] += v.y*w[r];
                        sums[4*i+2][r] += v.z*w[r];
                        sums[4*i+3][r] += v.w*w[r];
                    }
                }
                continue;
            }
#endif
            [[maybe_unused]] float batch[Width];
            if constexpr (Zipped) {
#pragma unroll
                for (int i = 0; i < Width / 4; ++i) {
                    [[maybe_unused]] int group = tail ? LongDownRows + tileIndex : 2 * tileIndex + i;
                    float4 v;
                    if constexpr (std::is_pointer_v<Input>)
                        v = reinterpret_cast<const float4 *>(x)[group*2048 + k*256 + j*32 + lane];
                    else
                        v = x.read(k,j,i,lane);
                    batch[4*i] = v.x;
                    batch[4*i+1] = v.y;
                    batch[4*i+2] = v.z;
                    batch[4*i+3] = v.w;
                }
            }
#pragma unroll
            for (int i = 0; i < Width; ++i) {
                float a;
                if constexpr (Zipped) a = batch[i];
                else a = x[src[i] + k*256 + j*32];
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    sums[i][r] += a * w[r];
            }
        }
    }
    if constexpr (Width==24) {
        // Reproduce a 16-route panel followed by an 8-route panel.
        // For the last eight rows the upper lanes reduce the up projection.
        float gates[32], values[32], last[32];
#pragma unroll
        for (int j=0; j<32; ++j) {
            int i = (j/8)*4+j%4, col = j/4%2;
            gates[j] = sums[i][col];
            values[j] = sums[i][2+col];
            last[j] = sums[16+i%8][col+2*(j/16)];
        }
        float gate = reduceScatter<16>(gates,lane);
        float value = reduceScatter<16>(values,lane);
        float g = reduceScatter<16>(last,lane);
        float v = __shfl_xor_sync(0xffffffff,g,16);
        int group = 2*tileIndex + lane/8, col = row + lane/4%2;
        y[(group*512+col)*4+lane%4] = silu(gate)*value;
        if (lane<16)
            y[((group+4)*512+col)*4+lane%4] = silu(g)*v;
    } else if constexpr (wide && Rows==4) {
        // Publish the same two 16-route activation panels as two ordinary
        // warps. Each half retains its own XOR tree and original columns.
#pragma unroll
        for (int halfTile=0; halfTile<2; ++halfTile) {
            float gates[32], values[32];
#pragma unroll
            for (int j=0; j<32; ++j) {
                int i = 16*halfTile + (j/8)*4 + j%4, col = j/4%2;
                gates[j] = sums[i][col];
                values[j] = sums[i][2+col];
            }
            float gate = reduceRoutes<InputFold>(gates,lane);
            float value = reduceRoutes<InputFold>(values,lane);
            int group = 2*tileIndex + 4*halfTile + lane/8;
            int col = row + lane/4%2;
            if constexpr (FoldStore)
                y[foldedActivation(group,col,lane)] = silu(gate)*value;
            else
                y[(group*512+col)*4+lane%4] = silu(gate)*value;
        }
    } else if constexpr (Fused) {
        // Assign adjacent lanes to the four components read together by down.
        // For a 32-dot warp the upper half supplies up to its gate partner.
        constexpr int cells = Width*channels;
        float gatePart[32];
        [[maybe_unused]] float upPart[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int i = (j%cells)/(4*channels)*4 + j%4, col = j/4%channels;
            if constexpr (cells == 32) {
                gatePart[j] = sums[i][col];
                upPart[j] = sums[i][channels+col];
            } else
                gatePart[j] = sums[i][col + (j/16)*channels];
        }
        float gate = reduceRoutes<InputFold>(gatePart,lane);
        float value;
        if constexpr (cells == 32)
            value = reduceRoutes<InputFold>(upPart,lane);
        else
            value = __shfl_xor_sync(0xffffffff,gate,16);
        if (lane < cells) {
            int group = (tail ? G::longRows+tileIndex : 2*tileIndex) + lane/(4*channels);
            int col = row + lane/4%channels;
            // Down never publishes padded routes. Fill those components too.
            if constexpr (FoldStore)
                y[foldedActivation(group,col,lane)] = silu(gate)*value;
            else
                y[(group*512+col)*4+lane%4] = silu(gate)*value;
        }
    } else {
#pragma unroll
        for (int base = 0; base < Width; base += 32 / Rows) {
            float partial[32];
#pragma unroll
            for (int j = 0; j < 32; ++j)
                partial[j] = sums[base + j/Rows][j%Rows];
            float z = reduceScatter<16>(partial, lane);
            int i = base + lane / Rows;
            if (i < tile.size) {
                int slot = groups->rows[tile.expert][tile.offset + i];
                F plane = Joint && lane%Rows >= channels ? out : y;
                plane[slot*512 + row + lane%channels] = z;
            }
        }
    }
}

template<int Type, int Rows, int Blocks, bool Bias, int Width = 8, bool Zipped = false,
         bool Pair = false, int Threads = 128, int Unroll = 1, bool Cooperative = false, class G = Groups>
__global__ void __launch_bounds__(Threads, Blocks)
routedTile(const G *groups, B weights, C x, F y) {
    routedProduct<Type,Rows,Bias,Width,Zipped,Pair,Threads,Unroll,Cooperative,false>(
        groups,weights,x,y,blockIdx.x);
}
