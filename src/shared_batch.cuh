#pragma once
// Preserve the logical slot identifiers, but change CTA order. Grid Y is
// routes + ceil(tokens / Group). A partial final group owns only real rows.
template<int Group,int Order>
__device__ __forceinline__ int sharedSlot(int routes) {
    int y = blockIdx.y;
    if constexpr (Order == 1) {
        int groups = gridDim.y - routes;
        return y < groups ? routes + y : y - groups;
    } else if constexpr (Order == 2) {
        constexpr int period = Group * 8 + 1;
        int band = y / period;
        return y == band * period ? routes + band : y - band - 1;
    } else {
        return y;
    }
}

// Keep the same activation-first product and lane-local addition order as
// packedDot. Clamp reads in a partial tile and suppress duplicate writes.
template<int N,int M,int Pitch,int Group,int Unroll,bool PackedInput=false>
__device__ __forceinline__ void sharedBatchDot(B w,C x,int row,int first,int tokens,float (&sum)[Group]) {
    int lane = threadIdx.x & 31;
    const auto q = reinterpret_cast<const char4 *>(w + row * N);
    const auto scales = reinterpret_cast<const uint2 *>(w + M * N) + row * (N / 128);
    C input[Group];
#pragma unroll
    for (int t=0; t<Group; ++t)
        input[t] = x + min(first+t,tokens-1) * Pitch + (PackedInput ? 4*lane : lane);
#pragma unroll Unroll
    for (int j=0; j<N/128; ++j) {
        char4 v = q[j * 32 + lane];
        uint2 d = scales[j];
#pragma unroll
        for (int t=0; t<Group; ++t) {
            C a = input[t] + 128*j;
            if constexpr (PackedInput) {
                auto f = *reinterpret_cast<const float4 *>(a);
                sum[t] += f.x * __half2float(__ushort_as_half(d.x & 65535)) * v.x;
                sum[t] += f.y * __half2float(__ushort_as_half(d.x >> 16)) * v.y;
                sum[t] += f.z * __half2float(__ushort_as_half(d.y & 65535)) * v.z;
                sum[t] += f.w * __half2float(__ushort_as_half(d.y >> 16)) * v.w;
                continue;
            }
            sum[t] += a[0] * __half2float(__ushort_as_half(d.x & 65535)) * v.x;
            sum[t] += a[32] * __half2float(__ushort_as_half(d.x >> 16)) * v.y;
            sum[t] += a[64] * __half2float(__ushort_as_half(d.y & 65535)) * v.z;
            sum[t] += a[96] * __half2float(__ushort_as_half(d.y >> 16)) * v.w;
        }
    }
#pragma unroll
    for (int t=0; t<Group; ++t)
        sum[t] = warpSum(sum[t]);
}
