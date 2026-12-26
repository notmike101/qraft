#pragma once
// One entry represents three or four repetitions of the same expert.
// The final slot is duplicated on a three-way group, but only written once.
// Pair-only and singleton groups continue to use the existing kernels.
template <int Type, int N, bool Codes, bool Vector = false>
__device__ __forceinline__ void fourDots(B w, C x, int slot, int code, int row, float (&z)[4]) {
    int lane = threadIdx.x & 31;
    int ids[4] = {slot, code & 255, (code >> 8) & 255, (code >> 16) & 255};
    C input[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        input[i] = x + (N == 2048 ? (ids[i] / 8) * 2048 : (ids[i] / 8) * 9216 + (ids[i] % 8) * 512);
#pragma unroll 1
    for (int k = 0; k < N; k += 256) {
        if constexpr (Type == Q6K) {
            B tile = w + (row / 16) * (210 * 32);
            int b = (row % 16) * 2 + k / 256;
            unsigned q = ((const unsigned *)tile)[b * 32 + lane];
            unsigned hi = ((const unsigned short *)(tile + 128 * 32))[b * 32 + lane];
            uint2 s = ((const uint2 *)(tile + 192 * 32))[b * 2 + lane / 16];
            float d = __half2float(((const half *)(tile + 208 * 32))[b]);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int lo = (q >> (16 * (j / 4) + 8 * (j % 2) + 4 * ((j / 2) % 2))) & 15;
                int sc = (signed char)((j < 4 ? s.x : s.y) >> (8 * (j % 4)));
                int q6 = lo + 16 * ((hi >> (j * 2)) & 3) - 32;
#pragma unroll
                for (int i = 0; i < 4; i++)
                    z[i] += routeValue<Vector>(input[i], k, j, lane) * d * (sc * q6);
            }
        } else {
            constexpr int bytes = Type == Q4K ? 144 : 176;
            B p = w + (row * (N / 256) + k / 256) * bytes;
            uint4 h = *(const uint4 *)p;
            float d = __half2float(__ushort_as_half(h.x & 65535));
            float m = __half2float(__ushort_as_half(h.x >> 16));
            unsigned sc[2] = {h.y & 0x3f3f3f3fu, (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u)};
            unsigned mn[2] = {h.z & 0x3f3f3f3fu, ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u)};
            unsigned high = Type == Q5K ? p[16 + lane] : 0;
            unsigned low = ((const unsigned *)(p + (Type == Q4K ? 16 : 48)))[lane];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int l = ((low >> (4 * j)) & 15) | (((high >> j) & 1) << 4);
                if constexpr (Codes && Type == Q5K)
                    l = j < 6 ? (low >> (j * 5)) & 31 : j == 6 ? (low >> 30) | ((high & 7) << 2) : high >> 3;
                int s = (sc[j / 4] >> (8 * (j % 4))) & 63;
                int b = (mn[j / 4] >> (8 * (j % 4))) & 63;
                float weight = d * (s * l) - m * b;
#pragma unroll
                for (int i = 0; i < 4; i++)
                    z[i] += routeValue<Vector>(input[i], k, j, lane) * weight;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
        z[i] = warpSum(z[i]);
}
template <int Type, bool Codes>
__device__ __forceinline__ void fourUp(Bank bank, C x, F out, const int *ids, int slot, int code) {
    int warp = threadIdx.x / 32;
    B w = bank.base + bank.offset(warp % 2, bank.slots) + size_t(ids[slot]) * bank.gate;
    float z[4] = {};
    fourDots<Type, 2048, Codes>(w, x, slot, code, 2 * blockIdx.x + warp / 2, z);
    __shared__ float part[16];
    if (!(threadIdx.x & 31)) {
#pragma unroll
        for (int i = 0; i < 4; i++)
            part[i * 4 + warp] = z[i];
    }
    __syncthreads();
    int i = threadIdx.x / 2;
    if (threadIdx.x < 8) {
        int peer = i ? ((code >> (8 * (i - 1))) & 255) : slot;
        if (i != 3 || peer != ((code >> 8) & 255)) {
            int j = i * 4 + 2 * (threadIdx.x % 2);
            out[peer / 8 * 9216 + peer % 8 * 512 + 2 * blockIdx.x + threadIdx.x % 2] =
                silu(part[j]) * part[j + 1];
        }
    }
}
template <int Type, bool Codes, bool Vector = false>
__device__ __forceinline__ void fourDown(B w, C x, F out, int slot, int code, int row) {
    float z[4] = {};
    fourDots<Type, 512, Codes, Vector>(w, x, slot, code, row, z);
    int ids[4] = {slot, code & 255, (code >> 8) & 255, (code >> 16) & 255};
    if (!(threadIdx.x & 31)) {
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (i != 3 || ids[3] != ids[2])
                out[ids[i] * 2048 + row] = z[i];
    }
}
