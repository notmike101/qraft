#pragma once
#include "warp_finish.cuh"

// A warp computes four gate dots for each (position, channel) pair.
// Preserve the two 128-column tiles and original FP32 product order.
template <int Positions, int Channels, int Finish, bool Pack = false>
__global__ void mixRows(B w, C low, C normalized, F out, int batch, F packed = nullptr) {
    static_assert(!Pack || Finish == 1);
    constexpr int P = Positions == 3 ? 4 : Positions == 6 ? 8 : Positions;
    constexpr int rows = 4 * Channels, outputs = rows * P;
    static_assert(outputs <= 32 && !(outputs & (outputs - 1)));
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.y * Positions;
    const int col = ((blockIdx.x * blockDim.x + threadIdx.x) / 32) * Channels;
    float sums[outputs] = {};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        float4 input[Positions];
#pragma unroll
        for (int i = 0; i < Positions; ++i) {
            C x = low + min(first + i, batch - 1) * 260 + k * 128 + lane;
            input[i] = make_float4(x[0], x[32], x[64], x[96]);
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            int block = 2 * (col + r / 4 + (r % 4) * 2048) + k;
            char4 q = reinterpret_cast<const char4 *>(w)[block * 32 + lane];
            uint2 d = reinterpret_cast<const uint2 *>(w + 8192 * 256)[block];
#pragma unroll
            for (int i = 0; i < Positions; ++i) {
                float &s = sums[rows * i + r];
                s += input[i].x * __half2float(__ushort_as_half(d.x & 65535)) * q.x;
                s += input[i].y * __half2float(__ushort_as_half(d.x >> 16)) * q.y;
                s += input[i].z * __half2float(__ushort_as_half(d.y & 65535)) * q.z;
                s += input[i].w * __half2float(__ushort_as_half(d.y >> 16)) * q.w;
            }
        }
    }
    if constexpr (Finish == 0) {
#pragma unroll
        for (int i = 0; i < Positions; ++i) {
#pragma unroll
            for (int j = 0; j < Channels; ++j) {
                float v = 0;
                int t = min(first + i, batch - 1);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float gate = sig(warpSum(sums[rows * i + 4 * j + c]));
                    v += normalized[t * 8192 + c * 2048 + col + j] * gate;
                }
                if (!lane && first + i < batch)
                    out[t * 2048 + col + j] = v * .25f;
            }
        }
    } else {
        constexpr int step = 32 / outputs;
        float gate = sig(finishTile<outputs>(sums, lane));
        int channel = col + (lane / step % rows) / 4;
        int token = first + lane / (rows * step);
        float v = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float g = __shfl_sync(0xffffffff, gate, c * step, 4 * step);
            if (token < batch && token < first + Positions)
                v += normalized[token * 8192 + c * 2048 + channel] * g;
        }
        if (!(lane % (4 * step)) && token < batch && token < first + Positions) {
            out[token * 2048 + channel] = v * .25f;
            if constexpr (Pack)
                packed[token * 2048 + (channel & ~127) + (channel & 31) * 4 + ((channel & 127) >> 5)] = v * .25f;
        }
    }
}

template <int P, int Channels, int Finish, int Threads = 128, bool Pack = false>
inline void launchMixRows(cudaStream_t s, B w, C low, C norm, F y, int batch, F packed = nullptr) {
    constexpr int grid = 2048 / (Channels * (Threads / 32));
    mixRows<P, Channels, Finish, Pack><<<dim3(grid, (batch + P - 1) / P), Threads, 0, s>>>(w, low, norm, y, batch, packed);
}
