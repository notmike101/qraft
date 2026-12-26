#pragma once
template <int Mode, int Type, int N, bool Layout = false, int U = 2, bool Planes = false, bool Codes = false>
__device__ __forceinline__ float fieldsK(B w, C x, int row = 0) {
    float sum = 0;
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
            // Both s*l and b are nonnegative and < 2^11.
            float p = Mode & 1 ? __uint_as_float(0x4b000000u + unsigned(s * l)) - 8388608.f : float(s * l);
            float mnval = Mode & 2 ? __uint_as_float(0x4b000000u | unsigned(b)) - 8388608.f : float(b);
            float dequant = d * p - m * mnval;
            if constexpr (Mode == 4)
                dequant = (d * float(s)) * float(l) - m * float(b);
            if constexpr (Mode == 5)
                dequant = (d * (__uint_as_float(0x4b000000u | unsigned(s)) - 8388608.f)) *
                              (__uint_as_float(0x4b000000u | unsigned(l)) - 8388608.f) -
                          m * mnval;
            sum += x[k + 32 * j + lane] * dequant;
        }
    }
    return warpSum(sum);
}
template <int Mode, int Type, bool Layout = false, int U = 2, bool Planes = false, int Warps = 4,
          bool WarpScale = false, bool Codes = false>
__global__ void fieldsUp(Bank a, B gate, B up, C x, F out, const int *ids) {
    int warp = threadIdx.x / 32, i = blockIdx.x * (Warps / 2) + warp / 2;
    int e = i / 512, row = i % 512, plane = warp & 1;
    float z;
    if (e == 8)
        z = packedDot<2048, 512>(plane ? up : gate, x, row);
    else {
        B w = a.base + a.offset(plane, a.slots) + size_t(ids[e]) * a.gate + row * (Type == Q4K ? 1152 : 1408);
        if constexpr (WarpScale)
            z = scaleWarp<Type, 2048, U>(w, x);
        else
            z = fieldsK<Mode, Type, 2048, Layout, U, Planes, Codes>(
                Planes ? w - row * (Type == Q4K ? 1152 : 1408) : w, x, row);
    }
    __shared__ float values[Warps];
    if (!(threadIdx.x & 31))
        values[warp] = z;
    __syncthreads();
    if (threadIdx.x < Warps / 2)
        out[blockIdx.x * (Warps / 2) + threadIdx.x] =
            silu(values[threadIdx.x * 2]) * values[threadIdx.x * 2 + 1];
}
