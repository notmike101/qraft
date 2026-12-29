#pragma once

// Compact a provable superset in shared memory. The slow path re-reads
// the original FP32 scores if the cutoff bin contains too many ties.
namespace short_list {
struct Status {
    int count;
};

// Inclusive prefix sum over 512 threads. Each call finishes all uses
// of the previous totals before the next collective reuses the storage.
__device__ __forceinline__ int prefix(int item, int *totals) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int sum = scanWarp(item);
    if (lane == 31)
        totals[warp] = sum;
    __syncthreads();
    int prior = lane < warp ? totals[lane] : 0;
    return sum + __reduce_add_sync(0xffffffff, prior);
}

template<int Mode>
__global__ void compact(const Input *in, const float *scores, int stride, int *ids, Status *status) {
    int t = blockIdx.x, i = threadIdx.x, lane = i % 32, warp = i / 32;
    int n = (in[t].pos + 1) / 4;
    if (n <= 512)
        return;
    C a = scores + t * stride;
    __shared__ int hist[512], totals[16], edge, count, quota, eligible;
    __shared__ unsigned cutoff;
    __shared__ uint2 slots[1024];
    hist[i] = 0;
    if (!i) {
        count = 0;
        cutoff = 0;
        quota = 512;
    }
    __syncthreads();
    for (int j = i; j < n; j += 512) {
        int bin = bucket(a[j]);
        if constexpr (Mode == 1) {
            atomicAdd(hist + bin, 1);
        } else {
            unsigned same = __match_any_sync(__activemask(), bin);
            if (lane == __ffs(same) - 1)
                atomicAdd(hist + bin, __popc(same));
        }
    }
    __syncthreads();
    int mass = hist[511 - i];
    int running = prefix(mass, totals);
    if (running >= 512 && running - mass < 512) {
        edge = 511 - i;
        eligible = running;
        status[t].count = running;
    }
    __syncthreads();
    if (eligible > 1024)
        return;

    // Each warp owns a contiguous interval. Tag each survivor with its
    // local rank so atomic reservation order can never break stable ties.
    int per = ((n + 511) / 512) * 32;
    int found = 0;
    unsigned lower = (1u << lane) - 1;
    for (int j = warp * per; j < min(n, (warp + 1) * per); j += 32) {
        int pos = j + lane;
        float score = pos < n ? a[pos] : 0.f;
        unsigned use = __ballot_sync(0xffffffff, pos < n && bucket(score) >= edge);
        if (use) {
            int base = 0, size = __popc(use);
            if (!lane)
                base = atomicAdd(&count, size);
            base = __shfl_sync(0xffffffff, base, 0);
            int rank = __popc(use & lower);
            if (use & (1u << lane))
                slots[base + rank] = make_uint2(__float_as_uint(score),
                                                (warp << 26) | ((found + rank) << 16) | pos);
            found += size;
        }
    }
    if (!lane)
        totals[warp] = found;
    __syncthreads();
    if (!warp) {
        int size = lane < 16 ? totals[lane] : 0;
        int offset = scanWarp(size) - size;
        if (lane < 16)
            totals[lane] = offset;
    }
    __syncthreads();
    uint2 pair[2] = {};
#pragma unroll
    for (int k = 0; k < 2; ++k)
        if (i + 512*k < count)
            pair[k] = slots[i + 512*k];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (i + 512*k < count) {
            unsigned tag = pair[k].y;
            int index = totals[tag >> 26] + ((tag >> 16) & 1023);
            slots[index] = make_uint2(pair[k].x, tag & 65535);
        }
    }
    __syncthreads();
    unsigned bits[2] = {};
    int index[2] = {};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (2*i+k < count) {
            uint2 item = slots[2*i+k];
            // Nonnegative keys plus one leave zero for padding.
            bits[k] = item.x + 1;
            index[k] = item.y;
        }
    }
    unsigned mask = 0;
#pragma unroll
    for (int bit = 24; bit >= 0; bit -= 8) {
        if (i < 256)
            hist[i] = 0;
        __syncthreads();
        unsigned top = cutoff;
        int need = quota;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (bits[k] && (bits[k] & mask) == top) {
                int bin = (bits[k] >> bit) & 255;
                if constexpr (Mode == 3) {
                    unsigned same = __match_any_sync(__activemask(), bin);
                    if (lane == __ffs(same) - 1)
                        atomicAdd(hist + bin, __popc(same));
                } else {
                    atomicAdd(hist + bin, 1);
                }
            }
        }
        __syncthreads();
        int size = i < 256 ? hist[255-i] : 0;
        int sum = prefix(size, totals);
        if (sum >= need && sum - size < need) {
            cutoff = top | (unsigned(255-i) << bit);
            quota = need - (sum - size);
        }
        mask |= 255u << bit;
        __syncthreads();
    }
    // Pack greater and equal counts into one prefix sum. Each half is
    // bounded by 1024, so no carry can cross the 16-bit boundary.
    int item = ((bits[0] > cutoff) + (bits[1] > cutoff)) * 65536 +
               (bits[0] == cutoff) + (bits[1] == cutoff);
    int prior = prefix(item, totals) - item;
    int ties = prior & 65535;
    int cursor = (prior >> 16) + min(ties, quota);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (bits[k] > cutoff || (bits[k] == cutoff && ties++ < quota))
            ids[t*512 + cursor++] = index[k];
    }
}
}
