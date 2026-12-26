#pragma once
#include "warp_finish.cuh"

// Each warp keeps the same lane-to-column mapping and addition order as
// dot<BF>. Reuse one conversion of the BF16 row across up to eight tokens.
// Output groups are padded only in registers for widths three and six.
template <int Width, int Rows, int Unroll>
__global__ void pleRows(const __nv_bfloat16 *__restrict__ w, C x, F y, int m) {
    constexpr int n = 2048;
    constexpr int padded = Width == 3 ? 4 : Width == 6 ? 8 : Width;
    constexpr int outputs = Rows * padded;
    static_assert(outputs <= 32 && !(outputs & (outputs - 1)));
    int lane = threadIdx.x & 31;
    int row = ((blockIdx.x * blockDim.x + threadIdx.x) / 32) * Rows;
    float sums[outputs] = {};
#pragma unroll Unroll
    for (int j = 0; j < n; j += 32) {
        float a[Width];
#pragma unroll
        for (int t = 0; t < Width; ++t)
            a[t] = x[t * n + j + lane];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float v = __bfloat162float(w[(row + r) * n + j + lane]);
#pragma unroll
            for (int t = 0; t < Width; ++t)
                sums[t * Rows + r] += a[t] * v;
        }
    }
    float result = finishTile<outputs>(sums, lane);
    constexpr int step = 32 / outputs;
    int id = lane / step;
    if (!(lane % step) && id < Width * Rows)
        y[(id / Rows) * m + row + id % Rows] = result;
}

template <int Width>
inline void launchPle(cudaStream_t s, const Tensor &t, C x, F y) {
    constexpr int unroll = Width <= 4 ? 4 : 2;
    require(t.type == BF && t.cols == 2048 && (t.rows == 8192 || t.rows == 2048) && t.gpu,
            "invalid BF16 PLE projection");
    pleRows<Width, 1, unroll><<<t.rows / 4, 128, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16 *>(t.gpu), x, y, t.rows);
}

inline void projectPle(cudaStream_t s, const Tensor &t, C x, F y, int width) {
    switch (width) {
    case 2: return launchPle<2>(s, t, x, y);
    case 3: return launchPle<3>(s, t, x, y);
    case 4: return launchPle<4>(s, t, x, y);
    case 6: return launchPle<6>(s, t, x, y);
    case 8: return launchPle<8>(s, t, x, y);
    default: throw std::runtime_error("PLE width");
    }
}
