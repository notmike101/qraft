// Group positions at the warp, retaining the lane order of laneHC.
// One row covers 16 uint4 loads per lane and 256 additions per position.
#pragma once
template<int T, int Unroll, int Stripe, bool Explicit, int Group>
__global__ void branchPairs(B w, const float4 *__restrict__ x, F low, int b) {
    int group = blockIdx.x, token = blockIdx.y;
    if constexpr (Stripe) {
        int index = blockIdx.y * gridDim.x + blockIdx.x;
        group = index / (Stripe * gridDim.y) * Stripe + index % Stripe;
        token = index / Stripe % gridDim.y;
    }
    int warp = (group * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    int row = warp / Group;
    token = (token * Group + warp % Group) * T;
    auto sc = reinterpret_cast<const uint4 *>(w + 260 * 8192) + row * 32;
    float sum[T] = {};
#pragma unroll Unroll
    for (int i = 0; i < 16; ++i) {
        uint4 q = reinterpret_cast<const uint4 *>(w)[row * 512 + i * 32 + lane];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned u = j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w;
            char4 z;
            memcpy(&z, &u, 4);
            auto p = sc[i * 2 + j / 2];
            uint2 d = (j & 1) ? make_uint2(p.z, p.w) : make_uint2(p.x, p.y);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                // The last column of an odd batch can read the first valid
                // position of this pair. Its accumulator is never published.
                const float4 *addr = x + (token + t < b ? token + t : token) * 2048
                                     + (4 * i + j) * 32 + lane;
                float4 a;
                if constexpr (Explicit) {
                    asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                        : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "l"(addr));
                } else a = *addr;
                sum[t] += a.x * __half2float(__ushort_as_half(d.x & 65535)) * z.x;
                sum[t] += a.y * __half2float(__ushort_as_half(d.x >> 16)) * z.y;
                sum[t] += a.z * __half2float(__ushort_as_half(d.y & 65535)) * z.z;
                sum[t] += a.w * __half2float(__ushort_as_half(d.y >> 16)) * z.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = warpSum(sum[t]);
        if (!lane && token + t < b) low[(token + t) * 260 + row] = row < 256 ? silu(v * .25f) : v;
    }
}
