#pragma once
// Probe the 5-8 route tiles from scheduleTails. Small tiles keep the v57 kernel.
// Each warp writes either 32 or 64 results, with the same XOR tree for each.
template<int Type, int Rows, int Blocks, bool Bias>
__global__ void __launch_bounds__(128, Blocks)
routedTile(const Groups *groups, B weights, C x, F y) {
    static_assert(Type == Q4K || Type == Q5K);
    static_assert(Rows == 4 || Rows == 8);
    constexpr int blockBytes = Type == Q4K ? 144 : 176, bytes = 8 * blockBytes;
    int lane = threadIdx.x % 32;
    if (blockIdx.y >= groups->used)
        return;
    Tile tile = groups->list[blockIdx.y];
    int row = Rows * (4 * blockIdx.x + threadIdx.x / 32);
    int src[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int slot = i < tile.size ? groups->rows[tile.expert][tile.offset + i] : 0;
        src[i] = (slot / 8) * 2048 + lane;
    }
    float sums[8][Rows] = {};
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        float d[Rows], dm[Rows];
        unsigned scales[Rows][2], mins[Rows][2], q[Rows], high[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            B p = weights + ((tile.expert * 512 + row + r) * bytes + k * blockBytes);
            uint4 h = *reinterpret_cast<const uint4 *>(p);
            d[r] = __half2float(__ushort_as_half(h.x & 65535));
            dm[r] = __half2float(__ushort_as_half(h.x >> 16));
            scales[r][0] = h.y & 0x3f3f3f3fu;
            mins[r][0] = h.z & 0x3f3f3f3fu;
            scales[r][1] = (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u);
            mins[r][1] = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u);
            q[r] = reinterpret_cast<const unsigned *>(p + (Type == Q4K ? 16 : 48))[lane];
            high[r] = Type == Q4K ? 0 : p[16 + lane];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float w[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                unsigned code;
                if constexpr (Type == Q4K)
                    code = (q[r] >> (4*j)) & 15;
                else
                    code = j < 6 ? (q[r] >> (5*j)) & 31
                         : j == 6 ? (q[r] >> 30) | ((high[r] & 7) << 2) : high[r] >> 3;
                unsigned scale = __byte_perm(scales[r][j/4], 0u, 0x4440u + j%4);
                float v = __uint_as_float(0x4b000000u + scale*code) - 8388608.f;
                float minCode;
                if constexpr (Bias)
                    minCode = __uint_as_float(__byte_perm(mins[r][j/4], 0x4b000000u, 0x7650u + j%4)) - 8388608.f;
                else
                    minCode = float(__byte_perm(mins[r][j/4], 0u, 0x4440u + j%4));
                w[r] = d[r] * v - dm[r] * minCode;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a = x[src[i] + k*256 + j*32];
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    sums[i][r] += a * w[r];
            }
        }
    }
#pragma unroll
    for (int base = 0; base < 8; base += 32 / Rows) {
        float partial[32];
#pragma unroll
        for (int j = 0; j < 32; ++j)
            partial[j] = sums[base + j/Rows][j%Rows];
        float z = reduceScatter<16>(partial, lane);
        int i = base + lane / Rows;
        if (i < tile.size) {
            int slot = groups->rows[tile.expert][tile.offset + i];
            y[slot*512 + row + lane%Rows] = z;
        }
    }
}
