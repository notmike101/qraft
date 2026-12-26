#pragma once
// Coarse bins only filter a superset. No approximation is used for
// the final selection. The inclusive histograms also give each tile a
// disjoint destination range in original block order.
struct BlockFilter {
    int hist[74][512], offset[74], threshold, count;
    float scores[1024];
    int source[1024];
    int bins[512];
};
__device__ __forceinline__ int bucket(float v) {
    return min(511, max(0, int(__float_as_uint(v) >> 18) - 119 * 32));
}
__device__ __forceinline__ int scanWarp(int v) {
#pragma unroll
    for (int k = 1; k < 32; k *= 2) {
        int a = __shfl_up_sync(0xffffffff, v, k);
        if ((threadIdx.x & 31) >= k)
            v += a;
    }
    return v;
}
template <bool Global = false> __global__ void tileHistogram(const Input *in, C values, BlockFilter *f) {
    int n = (in->pos + 1) / 4;
    if (n <= 512)
        return;
    int i = threadIdx.x, lane = i & 31, tile = blockIdx.x, j = tile * 512 + i;
    __shared__ int hist[512], totals[16];
    hist[i] = 0;
    int bin = j < n ? 511 - bucket(values[j]) : -1;
    __syncthreads();
    unsigned same = __match_any_sync(0xffffffff, bin);
    if (bin >= 0 && lane == __ffs(same) - 1)
        atomicAdd(hist + bin, __popc(same));
    __syncthreads();
    int local = hist[i];
    if constexpr (Global) {
        if (local)
            atomicAdd(f->bins + i, local);
    }
    int sum = scanWarp(local);
    if (lane == 31)
        totals[i / 32] = sum;
    __syncthreads();
    f->hist[tile][i] = sum + __reduce_add_sync(0xffffffff, lane < i / 32 ? totals[lane] : 0);
}
template <bool Global = false> __global__ void tileOffsets(const Input *in, BlockFilter *f) {
    if ((in->pos + 1) / 4 <= 512)
        return;
    int i = threadIdx.x;
    int total = 0;
    if constexpr (Global) {
        __shared__ int totals[16];
        total = scanWarp(f->bins[i]);
        if ((i & 31) == 31)
            totals[i / 32] = total;
        __syncthreads();
        total += __reduce_add_sync(0xffffffff, (i & 31) < i / 32 ? totals[i & 31] : 0);
    } else {
#pragma unroll
        for (int k = 0; k < 74; k++)
            total += f->hist[k][i];
    }
    __shared__ int first, parts[3];
    if (!i)
        first = 512;
    __syncthreads();
    unsigned active = __ballot_sync(0xffffffff, total >= 512);
    if (active && !(i & 31))
        atomicMin(&first, i + __ffs(active) - 1);
    __syncthreads();

    int x = i < 74 ? f->hist[i][first] : 0;
    int sum = scanWarp(x);
    if (i < 96 && i % 32 == 31)
        parts[i / 32] = sum;
    __syncthreads();
    sum += __reduce_add_sync(0xffffffff, (i & 31) < min(3, i / 32) ? parts[i & 31] : 0);
    if (i < 74)
        f->offset[i] = sum - x;
    if (i == 73) {
        f->count = sum;
        f->threshold = 511 - first;
    }
}
__global__ void filterScores(const Input *in, C scores, BlockFilter *f) {
    int n = (in->pos + 1) / 4;
    if (n <= 512 || f->count > 1024)
        return;
    int i = threadIdx.x, j = blockIdx.x * 512 + i, l = i & 31;
    float val = j < n ? scores[j] : 0;
    bool take = j < n && bucket(val) >= f->threshold;
    unsigned mask = __ballot_sync(0xffffffff, take);
    __shared__ int sizes[16];
    if (!l)
        sizes[i / 32] = __popc(mask);
    __syncthreads();
    int base = f->offset[blockIdx.x] + __reduce_add_sync(0xffffffff, l < i / 32 ? sizes[l] : 0);
    if (take) {
        int k = base + __popc(mask & ((1u << l) - 1));
        f->scores[k] = val;
        f->source[k] = j;
    }
}

// One decode row. Keep score bits in registers for every radix pass. A warp
// owns a contiguous slice, so ties can be resolved in the original order.
template <int Items, int Mode = 0, class Filter = BlockFilter>
__global__ __launch_bounds__(1024) void registerSelect(const Input *in, C scores, int stride, int *ids,
                                                       const Filter *filter = nullptr) {
    int t = blockIdx.x, i = threadIdx.x, n = (in[t].pos + 1) / 4;
    if (n <= 512)
        return;
    if constexpr (Mode == 1) {
        filter += t;
        if (filter->count > 1024)
            return;
        n = filter->count;
        scores = filter->scores;
        stride = 0; // Filtered storage already points at this row.
    }
    if constexpr (Mode == 2)
        if (filter->count <= 1024)
            return;
    int lane = i & 31, w = i / 32;
    __shared__ int hist[256], prior[32], ties[32], remaining;
    __shared__ unsigned prefix;
    unsigned values[Items];
    if (i == 0) {
        remaining = 512;
        prefix = 0;
    }
    int base = w * Items * 32 + lane;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int p = base + j * 32;
        values[j] = p < n ? __float_as_uint(scores[t * stride + p]) + 1 : 0;
    }
    __syncthreads();
    unsigned mask = 0;
#pragma unroll 1
    for (int bit = 24; bit >= 0; bit -= 8) {
        if (i < 256)
            hist[i] = 0;
        __syncthreads();
        unsigned top = prefix;
        int need = remaining;
#pragma unroll
        for (int j = 0; j < Items; j++) {
            unsigned v = values[j];
            if ((v & mask) == top) {
                int bin = (v >> bit) & 255;
                unsigned same = __match_any_sync(__activemask(), bin);
                if (lane == __ffs(same) - 1)
                    atomicAdd(hist + bin, __popc(same));
            }
        }
        __syncthreads();
        int sum = i < 256 ? hist[255 - i] : 0;
        int count = sum;
        for (int d = 1; d < 32; d *= 2) {
            int v = __shfl_up_sync(0xffffffff, sum, d);
            if (lane >= d)
                sum += v;
        }
        if (lane == 31)
            prior[w] = sum;
        __syncthreads();
        sum += __reduce_add_sync(0xffffffff, lane < w ? prior[lane] : 0);
        if (sum >= need && sum - count < need) {
            prefix = top | (unsigned(255 - i) << bit);
            remaining = need - (sum - count);
        }
        mask |= 255u << bit;
        __syncthreads();
    }
    unsigned threshold = prefix;
    int quota = remaining;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        gt += values[j] > threshold;
        eq += values[j] == threshold;
    }
    gt = __reduce_add_sync(0xffffffff, gt);
    eq = __reduce_add_sync(0xffffffff, eq);
    if (!lane) {
        prior[w] = gt;
        ties[w] = eq;
    }
    __syncthreads();
    gt = __reduce_add_sync(0xffffffff, lane < w ? prior[lane] : 0);
    eq = __reduce_add_sync(0xffffffff, lane < w ? ties[lane] : 0);
    int out = gt + min(eq, quota);
    unsigned lower = (1u << lane) - 1;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        unsigned v = values[j];
        unsigned tied = __ballot_sync(0xffffffff, v == threshold);
        bool keep = v > threshold || (v == threshold && eq + __popc(tied & lower) < quota);
        unsigned use = __ballot_sync(0xffffffff, keep);
        if (keep)
            ids[t * 512 + out + __popc(use & lower)] =
                Mode == 1 ? filter->source[base + j * 32] : base + j * 32;
        eq += __popc(tied);
        out += __popc(use);
    }
}

// Block-wide exact radix selection. Each warp owns a contiguous range in
// the last pass. Prefix counts determine both the tie quota and output base.
template <int N = 512, class Filter = BlockFilter>
__global__ void parallelSelect(const Input *in, C scores, int stride, int *ids,
                               const Filter *filter = nullptr) {
    static_assert(N == 256 || N == 512);
    int t = blockIdx.x, i = threadIdx.x, n = (in[t].pos + 1) / 4;
    if (n <= 512)
        return;
    if constexpr (N == 256)
        if (filter[t].count <= 1024)
            return;
    int lane = i & 31, warp = i / 32;
    __shared__ int hist[256], prior[32], ties[32], remaining;
    __shared__ unsigned prefix;
    if (!i) {
        remaining = 512;
        prefix = 0;
    }
    __syncthreads();
    C a = scores + t * stride;
    unsigned mask = 0;
#pragma unroll
    for (int bit = 24; bit >= 0; bit -= 8) {
        if (i < 256)
            hist[i] = 0;
        __syncthreads();
        unsigned top = prefix;
        int need = remaining;
        for (int j = i; j < n; j += N) {
            unsigned v = __float_as_uint(a[j]);
            if ((v & mask) == top) {
                int bin = (v >> bit) & 255;
                if (bit == 24) {
                    unsigned same = __match_any_sync(__activemask(), bin);
                    if (lane == __ffs(same) - 1)
                        atomicAdd(hist + bin, __popc(same));
                } else
                    atomicAdd(hist + bin, 1);
            }
        }
        __syncthreads();
        // Inclusive descending histogram scan, followed by a scan of warp totals.
        int sum = i < 256 ? hist[255 - i] : 0;
        int binCount = sum;
        for (int d = 1; d < 32; d *= 2) {
            int v = __shfl_up_sync(0xffffffff, sum, d);
            if (lane >= d)
                sum += v;
        }
        if (lane == 31)
            prior[warp] = sum;
        __syncthreads();
        int carry = lane < warp ? prior[lane] : 0;
        carry = __reduce_add_sync(0xffffffff, carry);
        sum += carry;
        if (sum >= need && sum - binCount < need) {
            prefix = top | (unsigned(255 - i) << bit);
            remaining = need - (sum - binCount);
        }
        mask |= 255u << bit;
        __syncthreads();
    }
    unsigned cutoff = prefix;
    int quota = remaining;
    int per = ((n + N - 1) / N) * 32;
    int lo = warp * per, hi = min(n, lo + per);
    int gt = 0, eq = 0;
    for (int j = lo + lane; j < hi; j += 32) {
        unsigned v = __float_as_uint(a[j]);
        gt += v > cutoff;
        eq += v == cutoff;
    }
    gt = __reduce_add_sync(0xffffffff, gt);
    eq = __reduce_add_sync(0xffffffff, eq);
    if (lane == 0) {
        prior[warp] = gt;
        ties[warp] = eq;
    }
    __syncthreads();
    gt = __reduce_add_sync(0xffffffff, lane < warp ? prior[lane] : 0);
    eq = __reduce_add_sync(0xffffffff, lane < warp ? ties[lane] : 0);
    int out = gt + min(eq, quota);
    unsigned lower = (1u << lane) - 1;
    for (int j = lo; j < hi; j += 32) {
        bool valid = j + lane < hi;
        unsigned v = valid ? __float_as_uint(a[j + lane]) : 0;
        unsigned tied = __ballot_sync(0xffffffff, valid && v == cutoff);
        bool keep = valid && (v > cutoff || (v == cutoff && eq + __popc(tied & lower) < quota));
        unsigned use = __ballot_sync(0xffffffff, keep);
        if (keep)
            ids[t * 512 + out + __popc(use & lower)] = j + lane;
        eq += __popc(tied);
        out += __popc(use);
    }
}
template <bool Global = false, bool Slim = false>
inline void compactSelect(cudaStream_t s, const Input *in, C scores, int stride, int *ids, BlockFilter *f) {
    tileHistogram<Global><<<74, 512, 0, s>>>(in, scores, f);
    tileOffsets<Global><<<1, 512, 0, s>>>(in, f);
    filterScores<<<74, 512, 0, s>>>(in, scores, f);
    // Both launches must fit alongside QKV, even the inactive fallback.
    if constexpr (Slim) {
        registerSelect<4, 1><<<1, 256, 0, s>>>(in, scores, stride, ids, f);
        parallelSelect<256><<<1, 256, 0, s>>>(in, scores, stride, ids, f);
    } else {
        registerSelect<1, 1><<<1, 1024, 0, s>>>(in, scores, stride, ids, f);
        registerSelect<37, 2><<<1, 1024, 0, s>>>(in, scores, stride, ids, f);
    }
}
