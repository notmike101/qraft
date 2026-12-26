#pragma once

// A group of eight lanes reads one 256-weight header. Each lane owns
// one 32-value subblock. It prepares the slope and offset for the entire
// warp instead of unpacking the same two coefficients in every lane.
// Both factors are exact: binary16 significand (11 bits) times at most
// 63*31 (11 bits) needs at most 22 of the available 24 FP32 bits.
template<int Type, int Rows, bool Short, int Blocks, bool Bits, int Unroll=1>
__global__ void __launch_bounds__(128, Blocks)
affineGate(const Groups *groups, B weights, C x, F y) {
    static_assert(Type == Q4K || Type == Q5K);
    static_assert(Rows == 4 || Rows == 8 || Rows == 16);
    static_assert(!Short || Rows >= 8);
    constexpr int bytes = Type == Q4K ? 144 : 176, width = Short ? 4 : 8;
    int lane = threadIdx.x % 32;
    if (blockIdx.y >= (Short ? groups->shortCount : groups->used))
        return;
    Tile tile = groups->list[Short ? 767 - blockIdx.y : blockIdx.y];
    int row = Rows * (4 * blockIdx.x + threadIdx.x / 32);
    int src[width];
#pragma unroll
    for (int i = 0; i < width; ++i) {
        int slot = i < tile.size ? groups->rows[tile.expert][tile.offset+i] : 0;
        src[i] = (slot / 8) * 2048 + lane;
    }
    float sums[width][Rows] = {};
#pragma unroll Unroll
    for (int k = 0; k < 8; ++k) {
        B base = weights + ((tile.expert * 512 + row) * 8 + k) * bytes;
        float slopes[Rows/4], biases[Rows/4];
#pragma unroll
        for (int g = 0; g < Rows/4; ++g) {
            B p = base + (4*g + lane/8)*8*bytes;
            uint4 h = *reinterpret_cast<const uint4 *>(p);
            unsigned shift = 8 * (lane % 4);
            unsigned lo = h.y >> shift, mn = h.z >> shift, hi = h.w >> shift;
            unsigned sc = lane & 4 ? ((hi & 15) | ((lo >> 2) & 48)) : lo & 63;
            unsigned off = lane & 4 ? (((hi >> 4) & 15) | ((mn >> 2) & 48)) : mn & 63;
            slopes[g] = __half2float(__ushort_as_half(h.x & 65535)) * float(sc);
            biases[g] = __half2float(__ushort_as_half(h.x >> 16)) * float(off);
        }
        unsigned words[Rows], high[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            B p = base + r*8*bytes;
            words[r] = reinterpret_cast<const unsigned *>(p + (Type == Q4K ? 16 : 48))[lane];
            high[r] = Type == Q4K ? 0 : p[16+lane];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float w[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                unsigned q;
                if constexpr (Type == Q4K)
                    q = (words[r] >> (4*j)) & 15;
                else
                    q = j < 6 ? (words[r] >> (5*j)) & 31
                         : j == 6 ? (words[r] >> 30) | ((high[r] & 7) << 2) : high[r] >> 3;
                float code = Bits ? __uint_as_float(0x4b000000u | q) - 8388608.f : float(q);
                int owner = (r%4)*8 + j;
                float slope = __shfl_sync(0xffffffff, slopes[r/4], owner);
                float bias = __shfl_sync(0xffffffff, biases[r/4], owner);
                w[r] = __fmaf_rn(slope, code, -bias);
            }
#pragma unroll
            for (int i = 0; i < width; ++i) {
                float a = x[src[i] + k*256 + j*32];
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    sums[i][r] += a * w[r];
            }
        }
    }
#pragma unroll
    for (int base = 0; base < width; base += 32 / Rows) {
        float partial[32];
#pragma unroll
        for (int j = 0; j < 32; ++j)
            partial[j] = sums[base + j/Rows][j%Rows];
        float result = reduceScatter<16>(partial, lane);
        int i = base + lane / Rows;
        if (i < tile.size) {
            int slot = groups->rows[tile.expert][tile.offset + i];
            y[slot*512 + row + lane%Rows] = result;
        }
    }
}
