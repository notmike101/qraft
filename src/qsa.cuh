#pragma once
#include "linear.cuh"
#include "parallel_select.cuh"
// Calibration only. Record the last 512 prompt queries and a maximum of
// 512 decode rows at their absolute offsets, including the applied RoPE.
__global__ void copyIndexProbes(const Input *in, C x, F records, int prompt, int layer) {
    int t = blockIdx.x, offset = in[t].pos - prompt + 512;
    if (offset >= 0 && offset < 1024)
        records[(offset * 10 + layer) * 512 + threadIdx.x] = x[t * 512 + threadIdx.x];
}
struct Cache {
    half *kv, *index;
    F tail;
};
__device__ inline float rotate(float x, int i, int pos) {
    __shared__ float buf[64];
    if (i < 64)
        buf[i] = x;
    __syncthreads();
    if (i >= 64)
        return x;
    float a = float(pos) * powf(1e7f, -float(i % 32) / 32);
    return cosf(a) * x + sinf(a) * (i < 32 ? -buf[i + 32] : buf[i - 32]);
}
__global__ void rope(const Input *in, F q, C k, C v, C qw, C kw, Cache c) {
    int i = threadIdx.x, t = blockIdx.y, h = blockIdx.x, p = in[t].pos;
    int j = t * 8192 + h * 512 + i;
    float a = h < 16 ? q[j] : k[t * 512 + (h - 16) * 256 + i];
    a *= rsqrtf(reduce(a * a) / 256 + 1e-6f) * (h < 16 ? qw[i] : kw[i]);
    a = rotate(a, i, p);
    if (h < 16)
        q[j] = a;
    else {
        int z = (h - 16) * 256 + i;
        c.kv[p * 1024 + z] = __float2half(a);
        c.kv[p * 1024 + 512 + z] = __float2half(v[t * 512 + z]);
    }
}
__device__ __forceinline__ void normalizeIndexQuery(const Input *in, F q, C w) {
    int i = threadIdx.x, j = blockIdx.x * 128 + i;
    float x = q[j];
    x *= rsqrtf(reduce(x * x) / 128 + 1e-6f) * w[i];
    q[j] = rotate(x, i, in[blockIdx.x / 4].pos);
}
__global__ void indexQuery(const Input *in, F q, C w) {
    normalizeIndexQuery(in, q, w);
}
// A partial block is never ranked. The four raw keys span chunk boundaries.
__device__ __forceinline__ void poolSequential(const Input *in, C key, C gamma, Cache c, int batch) {
    int i = threadIdx.x;
    for (int t = 0; t < batch; t++) {
        int p = in[t].pos;
        c.tail[(p % 4) * 128 + i] = key[t * 128 + i];
        if (p % 4 == 3) {
            float v = 0;
            for (int j = 0; j < 4; j++)
                v += c.tail[j * 128 + i] * .25f;
            v *= rsqrtf(reduce(v * v) / 128 + 1e-6f) * gamma[i];
            c.index[(p / 4) * 128 + i] = __float2half(rotate(v, i, p - 3));
            __syncthreads();
        }
    }
}
__global__ void pool(const Input *in, C key, C gamma, Cache c, int batch) {
    poolSequential(in, key, gamma, c, batch);
}
// Group the four index-query heads and completed key blocks in one grid.
// Aligned complete blocks have no dependencies on old tail values. A split
// chunk uses one ordered CTA, which is also the incremental decode case.
__global__ void prepareIndex(const Input *in, F q, C w, C key, C gamma, Cache c, int batch) {
    int block = int(blockIdx.x) - 4 * batch;
    if (block < 0) {
        normalizeIndexQuery(in, q, w);
        return;
    }
    if ((in->pos | batch) & 3) {
        if (!block)
            poolSequential(in, key, gamma, c, batch);
        return;
    }
    int i = threadIdx.x, t = 4 * block, p = in[t].pos;
    float v = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float a = key[(t + j) * 128 + i];
        v += a * .25f;
        if (t + 4 == batch)
            c.tail[j * 128 + i] = a;
    }
    v *= rsqrtf(reduce(v * v) / 128 + 1e-6f) * gamma[i];
    c.index[(p / 4) * 128 + i] = __float2half(rotate(v, i, p));
}
// Load the one query just once per thread. Each warp shares one index
// row among all four heads, preserving the original scalar sums.
__global__ void decodeScores(const Input *in, C query, Cache c, F scores) {
    int lane = threadIdx.x & 31;
    int b = blockIdx.x * 4 + threadIdx.x / 32, count = (in->pos + 1) / 4;
    if (count <= 512 || b >= count)
        return;
    float q[4][4];
#pragma unroll
    for (int h = 0; h < 4; h++)
#pragma unroll
        for (int i = 0; i < 4; i++)
            q[h][i] = query[h * 128 + i * 32 + lane];
    for (; b < count; b += gridDim.x * 4) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
            v[i] = __half2float(c.index[b * 128 + i * 32 + lane]);
        float s = 0;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float z = 0;
#pragma unroll
            for (int i = 0; i < 4; i++)
                z += q[h][i] * v[i];
            s += fmaxf(0, warpSum(z));
        }
        if (!lane)
            scores[b] = s * rsqrtf(128.f);
    }
}
// A warp scores T query rows against one pooled key at a time.
// Independent bounds preserve the causal mask even for partial tiles.
template <int T> __global__ void scoreTile(const Input *in, C query, Cache c, F scores, int stride, int batch) {
    int lane = threadIdx.x % 32, first = blockIdx.y * T;
    int count[T], limit = 0;
    float q[T][4][4];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        int n = first + t < batch ? (in[first + t].pos + 1) / 4 : 0;
        count[t] = n > 512 ? n : 0;
        limit = max(limit, count[t]);
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                q[t][h][i] = count[t] ? query[(first + t) * 512 + h * 128 + i * 32 + lane] : 0;
    }
    for (int j = blockIdx.x * 4 + threadIdx.x / 32; j < limit; j += gridDim.x * 4) {
        float k[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
            k[i] = __half2float(c.index[j * 128 + i * 32 + lane]);
#pragma unroll
        for (int t = 0; t < T; t++) {
            float s = 0;
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float v = 0;
#pragma unroll
                for (int i = 0; i < 4; i++)
                    v += q[t][h][i] * k[i];
                s += fmaxf(0, warpSum(v));
            }
            if (!lane && j < count[t])
                scores[(first + t) * stride + j] = s * rsqrtf(128.f);
        }
    }
}
// Match the first reduction levels locally, then reduce the remaining
// lanes with the same butterfly. A warp owns 32/W independent keys.
template <int W, int T, bool Clear = false>
__global__ void scoreGroups(const Input *in, C query, Cache c, F scores, int stride, int batch,
                            BlockFilter *f = nullptr) {
    if constexpr (Clear) {
        static_assert(W == 16 && T == 1);
        if (blockIdx.x < 4)
            f->bins[blockIdx.x * 128 + threadIdx.x] = 0;
    }
    constexpr int L = 32 / W, Rows = 128 / W;
    int lane = threadIdx.x % W, first = blockIdx.y * T;
    int count[T], limit = 0;
    float q[T][4][4][L];
#pragma unroll
    for (int t = 0; t < T; t++) {
        int n = first + t < batch ? (in[first + t].pos + 1) / 4 : 0;
        count[t] = n > 512 ? n : 0;
        limit = max(limit, count[t]);
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int r = 0; r < L; r++)
                    q[t][h][i][r] = count[t] ? query[(first + t) * 512 + h * 128 + i * 32 + r * W + lane] : 0;
    }
    int base = blockIdx.x * Rows + (threadIdx.x / 32) * L;
    for (; base < limit; base += gridDim.x * Rows) {
        int j = base + (threadIdx.x % 32) / W;
        float k[4][L];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int r = 0; r < L; r++)
                k[i][r] = __half2float(c.index[min(j, limit - 1) * 128 + i * 32 + r * W + lane]);
#pragma unroll
        for (int t = 0; t < T; t++) {
            float s = 0;
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float v[L] = {};
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int r = 0; r < L; r++)
                        v[r] += q[t][h][i][r] * k[i][r];
#pragma unroll
                for (int d = L / 2; d; d /= 2)
#pragma unroll
                    for (int r = 0; r < d; r++)
                        v[r] += v[r + d];
#pragma unroll
                for (int d = W / 2; d; d /= 2)
                    v[0] += __shfl_xor_sync(0xffffffff, v[0], d, W);
                s += fmaxf(0, v[0]);
            }
            if (!lane && j < count[t])
                scores[(first + t) * stride + j] = s * rsqrtf(128.f);
        }
    }
}
__global__ void score(const Input *in, C query, Cache c, F scores, int stride) {
    int t = blockIdx.y, l = threadIdx.x % 32;
    int count = (in[t].pos + 1) / 4;
    if (count <= 512)
        return;
    for (int b = blockIdx.x * 4 + threadIdx.x / 32; b < count; b += gridDim.x * 4) {
        float s = 0;
        for (int h = 0; h < 4; h++) {
            float x = 0;
            for (int i = l; i < 128; i += 32)
                x += query[t * 512 + h * 128 + i] * __half2float(c.index[b * 128 + i]);
            s += fmaxf(0, warpSum(x));
        }
        if (l == 0)
            scores[t * stride + b] = s * rsqrtf(128.f);
    }
}
// MSD radix selection over nonnegative floats. Emit in ascending block order,
// taking earlier IDs on threshold ties for reproducibility.
__global__ void selectBlocks(const Input *in, C scores, int stride, int *ids, bool parallel = false) {
    int t = blockIdx.x, i = threadIdx.x, n = (in[t].pos + 1) / 4;
    if (n <= 512)
        return;
    __shared__ int bin[256], count;
    __shared__ unsigned prefix;
    if (i == 0) {
        prefix = 0;
        count = 512;
    }
    __syncthreads();
    C a = scores + t * stride;
    unsigned mask = 0;
    for (int bit = 24; bit >= 0; bit -= 8) {
        bin[i] = 0;
        __syncthreads();
        for (int j = i; j < n; j += 256) {
            unsigned k = __float_as_uint(a[j]);
            if ((k & mask) == prefix)
                atomicAdd(bin + ((k >> bit) & 255), 1);
        }
        __syncthreads();
        if (i == 0) {
            for (int k = 255; k >= 0; k--) {
                if (count <= bin[k]) {
                    prefix |= unsigned(k) << bit;
                    break;
                }
                count -= bin[k];
            }
        }
        mask |= 255u << bit;
        __syncthreads();
    }
    if (parallel) {
        if (i >= 32)
            return;
        int emitted = 0, ties = count;
        unsigned lower = (1u << i) - 1;
        for (int j = 0; j < n && emitted < 512; j += 32) {
            bool valid = j + i < n;
            unsigned code = valid ? __float_as_uint(a[j + i]) : 0;
            unsigned equal = __ballot_sync(0xffffffff, valid && code == prefix);
            bool keep = valid && (code > prefix || (code == prefix && __popc(equal & lower) < ties));
            unsigned maskOut = __ballot_sync(0xffffffff, keep);
            if (keep)
                ids[t * 512 + emitted + __popc(maskOut & lower)] = j + i;
            ties -= __popc(equal);
            emitted += __popc(maskOut);
        }
    } else if (i == 0) {
        int k = 0;
        for (int j = 0; j < n && k < 512; j++) {
            unsigned code = __float_as_uint(a[j]);
            if (code > prefix || (code == prefix && count-- > 0))
                ids[t * 512 + k++] = j;
        }
    }
}
__device__ inline int source(int j, int n, const int *ids) {
    if (n / 4 <= 512)
        return j;
    return j < 2048 ? ids[j / 4] * 4 + j % 4 : (n / 4) * 4 + j - 2048;
}
#include "attention_tile.cuh"
__global__ void attend(const Input *in, C q, Cache c, const int *ids, F partial, int chunks) {
    int h = blockIdx.y, t = blockIdx.z, n = in[t].pos + 1;
    int end = min(512, n / 4) * 4 + n % 4;
    int i = threadIdx.x, l = i % 32, w = i / 32;
    int start = blockIdx.x * 64;
    if (start >= end)
        return;
    C query = q + t * 8192 + h * 512;
    __shared__ float logits[64], peak;
    int limit = min(64, end - start);
    for (int j = w; j < limit; j += 8) {
        int row = source(start + j, n, ids + t * 512);
        const half *k = c.kv + row * 1024 + (h / 8) * 256;
        float v = 0;
        for (int r = l; r < 256; r += 32)
            v += query[r] * __half2float(k[r]);
        v = warpSum(v);
        if (!l)
            logits[j] = v * .0625f;
    }
    __syncthreads();
    if (!i) {
        float m = -INFINITY;
        for (int j = 0; j < limit; j++)
            m = fmaxf(m, logits[j]);
        peak = m;
    }
    __syncthreads();
    float p = i < limit ? expf(logits[i] - peak) : 0;
    float sum = reduce(p);
    if (i < limit)
        logits[i] = p;
    __syncthreads();
    float val = 0;
    for (int j = 0; j < limit; j++) {
        int row = source(start + j, n, ids + t * 512);
        val += logits[j] * __half2float(c.kv[row * 1024 + 512 + (h / 8) * 256 + i]);
    }
    F result = partial + ((t * 16 + h) * chunks + blockIdx.x) * 258;
    result[i] = val;
    if (!i) {
        result[256] = peak;
        result[257] = sum;
    }
}
template<bool Packed = false, bool Parallel = false>
__global__ void combine(const Input *in, C q, C partial, int chunks, F out) {
    int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x, n = in[t].pos + 1;
    int count = (min(512, n / 4) * 4 + n % 4 + 63) / 64;
    C p = partial + (t * 16 + h) * chunks * 258;
    float z = 0, sum = 0, m = -INFINITY;
    // At most 32 complete chunks and one tail. Only the max changes
    // reduction order. Retain the original sequence of FP32 multiply-adds.
    if (Parallel && count >= 32) {
        int lane = i & 31;
        float peak = p[lane * 258 + 256];
        float weight = p[lane * 258 + 257];
        m = peak;
#pragma unroll
        for (int d = 16; d; d >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        if (count == 33)
            m = fmaxf(m, p[32 * 258 + 256]);
        float scale = expf(peak - m);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            float a = __shfl_sync(0xffffffff, scale, j);
            z += p[j * 258 + i] * a;
            sum += __shfl_sync(0xffffffff, weight, j) * a;
        }
        p += 32 * 258;
        count -= 32;
    } else {
        for (int j = 0; j < count; j++)
            m = fmaxf(m, p[j * 258 + 256]);
    }
    for (int j = 0; j < count; j++, p += 258) {
        float a = expf(p[256] - m);
        z += p[i] * a;
        sum += p[257] * a;
    }
    int col = Packed ? (i & 128) + (i & 31) * 4 + ((i >> 5) & 3) : i;
    out[t * 4096 + h * 256 + col] = z / sum * sig(q[t * 8192 + h * 512 + 256 + i]);
}