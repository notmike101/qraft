#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "model.h"
#include <nvtx3/nvToolsExt.h>
#define CHECK(expr)                                                                                            \
    do {                                                                                                       \
        auto rc = (expr);                                                                                      \
        if (rc != cudaSuccess)                                                                                 \
            throw std::runtime_error(string(#expr) + " " + cudaGetErrorString(rc));                            \
    } while (0)
struct Range {
    explicit Range(const char *s) { nvtxRangePushA(s); }
    ~Range() { nvtxRangePop(); }
};
#include "device_math.cuh"
__device__ inline float warpSum(float v) {
    for (int k = 16; k; k /= 2)
        v += __shfl_xor_sync(0xffffffff, v, k);
    return v;
}
__device__ inline float reduce(float x) {
    __shared__ float s[32];
    int i = threadIdx.x;
    x = warpSum(x);
    __syncthreads();
    if (!(i % 32))
        s[i / 32] = x;
    __syncthreads();
    return warpSum((i % 32 < blockDim.x / 32) ? s[i % 32] : 0.f);
}

__device__ inline float hf(B data) {
    return __half2float(*(const half *)data);
}
__device__ inline int scale(B p, int j) {
    return j < 4 ? (p[j] & 63) : ((p[j + 4] & 15) | ((p[j - 4] >> 6) << 4));
}
__device__ inline int minimum(B p, int j) {
    return j < 4 ? (p[j + 4] & 63) : ((p[j + 4] >> 4) | ((p[j] >> 6) << 4));
}
__device__ __constant__ int iq[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#ifdef QRAFT_DYNAMIC5S
// One signed six-bit scale per 32 entries. Low and high nibbles
// index the same nonlinear codebook as IQ4_NL. Preserve the FP32 scale.
__device__ __forceinline__ float iqXsWeight(B p, int group, int lane) {
    int hi = (p[2 + group / 4] >> (2 * (group % 4))) & 3;
    int lo = (p[4 + group / 2] >> (4 * (group % 2))) & 15;
    int code = (p[8 + 16 * group + lane % 16] >> (4 * (lane / 16))) & 15;
    return (hf(p) * (lo + 16 * hi - 32)) * iq[code];
}
#endif
// One warp computes a packed matrix row. Each lane consumes adjacent
// bytes of each 32-value group, reusing the row's superblock headers.
template <int T> __device__ inline float dot(B p, C x, int n) {
    int l = threadIdx.x % 32;
    float sum = 0;
    if constexpr (T == F32 || T == BF) {
        for (int j = l; j < n; j += 32) {
            float a;
            if constexpr (T == F32)
                a = ((C)p)[j];
            else
                a = __bfloat162float(((const __nv_bfloat16 *)p)[j]);
            sum += x[j] * a;
        }
    } else if constexpr (T == Q8) {
        for (int k = 0; k < n; k += 32, p += 34)
            sum += x[k + l] * hf(p) * ((const signed char *)p)[2 + l];
#ifdef QRAFT_DYNAMIC5S
    } else if constexpr (T == IQ4XS) {
        for (int k = 0; k < n; k += 256, p += 136) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sum += x[k + 32 * j + l] * iqXsWeight(p, j, l);
        }
#endif
    } else if constexpr (T == Q6K) {
        for (int k = 0; k < n; k += 256, p += 210) {
            float d = hf(p + 208);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int low = (p[64 * (j / 4) + 32 * (j % 2) + l] >> (4 * ((j / 2) % 2))) & 15;
                int high = (p[128 + 32 * (j / 4) + l] >> (2 * (j % 4))) & 3;
                int sc = ((const signed char *)p)[192 + j * 2 + l / 16];
#ifdef QRAFT_DYNAMIC5
                // Match the grouped gate's dequantize-before-FMA order.
                sum += x[k + 32 * j + l] * (d * (sc * (low + high * 16 - 32)));
#else
                sum += x[k + 32 * j + l] * d * (sc * (low + high * 16 - 32));
#endif
            }
        }
    } else {
        constexpr int extra = T == Q5K ? 32 : 0;
        for (int k = 0; k < n; k += 256, p += 144 + extra) {
            float d = hf(p), m = hf(p + 2);
            int hi = extra ? p[16 + l] : 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int q = (p[16 + extra + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15;
                q += ((hi >> j) & 1) * 16;
                sum += x[k + j * 32 + l] * (d * (scale(p + 4, j) * q) - m * minimum(p + 4, j));
            }
        }
    }
    return warpSum(sum);
}
template <int T>
__global__ void gemv(B w, C x, F y, int n, int m, int rowBytes, const int *ids, int active, bool down,
                     int stride) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= m)
        return;
    int t = blockIdx.y, idx = t * active + blockIdx.z;
    int e = ids ? ids[idx] : (active == 8 ? idx : 0);
    float v = dot<T>(w + size_t(e * m + row) * rowBytes, x + (down ? idx : t) * stride, n);
    if (threadIdx.x % 32 == 0)
        y[idx * m + row] = v;
}
// Preserve per-lane accumulation order while amortizing each packed load.
template <int Tile> __global__ void rowsQ8(B w, C x, F y, int n, int m, int pitch, int batch) {
    int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= m)
        return;
    int first = blockIdx.y * Tile;
    B p = w + size_t(row) * (n / 32) * 34;
    float sums[Tile] = {};
    for (int j = lane; j < n; j += 32, p += 34) {
        float d = hf(p), q = float(((const signed char *)p)[2 + lane]);
#pragma unroll
        for (int i = 0; i < Tile; i++) {
            if (first + i < batch)
                sums[i] += x[(first + i) * pitch + j] * d * q;
        }
    }
    for (int i = 0; i < Tile; i++) {
        float a = warpSum(sums[i]);
        if (!lane && first + i < batch)
            y[(first + i) * m + row] = a;
    }
}
// The output projection is a Q6_K matrix. For block verification load
// each packed value once across all positions and keep the original FMA order.
template <int T> __global__ void headTile(B w, C x, F out, int n, int m, int batch) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x & 31;
    B p = w + row * (n / 256) * 210;
    float sums[T] = {};
    for (int k = 0; k < n; k += 256, p += 210) {
        float d = hf(p + 208);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int lo = (p[64 * (j / 4) + 32 * (j % 2) + l] >> (4 * ((j / 2) % 2))) & 15;
            int hi = (p[128 + 32 * (j / 4) + l] >> (2 * (j % 4))) & 3;
            int sc = ((const signed char *)p)[192 + 2 * j + l / 16];
            float weight = float(sc * (lo + hi * 16 - 32));
#pragma unroll
            for (int t = 0; t < T; t++)
                sums[t] += x[min(t, batch - 1) * n + k + 32 * j + l] * d * weight;
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float v = warpSum(sums[t]);
        if (!l && t < batch)
            out[t * m + row] = v;
    }
}
#include "matrix.cuh"
#include "packed.cuh"
#include "static_q8.cuh"
#include "verify_matrix.cuh"
#include "panel.cuh"
#include "float_matrix.cuh"
struct Prefill {
    // Optional 8 x 4096 floats. The verifier owns it on the compute stream.
    float4 *verifyScratch = nullptr;
    bool panels = false, floatMatrices = false, batchQ8 = false, staticQ8 = false, shapeQ8 = false;
    // Optional 8 MiB in the prefill diagnostic only.
    float4 *stripeScratch = nullptr;
    bool splitTiles = false, promptExperts = false, wideQ4 = false;
    bool stripes = false, denseScatter = false, scatter = false, square = false, tiles = false,
         expertMatrix = false;
    bool packed = false;
    bool matrix = false;
    bool reuse = false;
    Byte *staging = nullptr;
    bool gather = false;
};
inline thread_local Prefill prefill;
inline void linear(cudaStream_t s, const Tensor &a, C x, F y, int batch, const int *ids = nullptr,
                   bool down = false, int stride = 0, bool local = false) {
    int m = a.rows, n = a.cols, r = int(rowBytes(a.type, n)), count = ids ? 8 : 1;
    require(a.gpu && (ids ? a.planes == 256 : a.planes == 1), "linear shape");
    if (prefill.floatMatrices && batch >= 64 && batch % 8 == 0 && !ids && !down && m % 128 == 0 &&
        n % 32 == 0 && (a.type == BF || a.type == F32)) {
        if (a.type == BF)
            launchFloat<BF, 8, 8, 4, 4>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
        else
            launchFloat<F32, 8, 8, 1, 4>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
        return;
    }
    if (prefill.packed && a.type == Q6K && !ids && m == 248320 && batch >= 2 && batch <= 8) {
        if (batch == 2)
            headTile<2><<<m / 4, 128, 0, s>>>(a.gpu, x, y, n, m, batch);
        else if (batch <= 4)
            headTile<4><<<m / 4, 128, 0, s>>>(a.gpu, x, y, n, m, batch);
        else
            headTile<8><<<m / 4, 128, 0, s>>>(a.gpu, x, y, n, m, batch);
        return;
    }
    if (prefill.packed && a.type == Q8 && !ids) {
        if (prefill.verifyScratch && (batch == 2 || batch == 3 || batch == 4 || batch == 6 || batch == 8)) {
            if (prefill.panels &&
                panelProjection(s, a.gpu, x, y, n, m, stride ? stride : n, batch, prefill.verifyScratch))
                return;
            if (verifyProjection(s, a.gpu, x, y, n, m, stride ? stride : n, batch, prefill.verifyScratch))
                return;
        }
        // Measured Q8 prefill shapes only. The 240-position tail has a
        // different optimal stripe. No changes to any verifier width.
        if (prefill.batchQ8 && (batch == 256 || batch == 240)) {
            int pitch = stride ? stride : n;
            if (prefill.shapeQ8 && a.planes == 1) {
                // Each tile divides both full batches. HC up reads only the
                // first 256 of the 260 values produced by down/inject.
                if (n == 8192 && pitch == n && m == 260) {
                    staticPrompt<4, 8, 2, 1, 5, false, 8192>
                        <<<dim3((m + 15) / 16, batch / 8), 128, 0, s>>>(a.gpu, x, y, m, batch);
                    return;
                }
                if (n == 256 && pitch == 260 && m == 8192) {
                    staticPrompt<4, 16, 2, 4, 4, false, 256, 260>
                        <<<dim3(m / 16, batch / 16), 128, 0, s>>>(a.gpu, x, y, m, batch);
                    return;
                }
                if (n == 4096 && pitch == n && m == 2048) {
                    staticPrompt<4, 16, 2, 4, 4, false, 4096>
                        <<<dim3(m / 16, batch / 16), 128, 0, s>>>(a.gpu, x, y, m, batch);
                    return;
                }
                if (n == 2048 && pitch == n && m == 512) {
                    if (batch == 256)
                        staticPrompt<4, 8, 2, 4, 5, false>
                            <<<dim3(m / 16, batch / 8), 128, 0, s>>>(a.gpu, x, y, m, batch);
                    else
                        staticPrompt<8, 8, 4, 4, 3, false>
                            <<<dim3(m / 32, batch / 8), 128, 0, s>>>(a.gpu, x, y, m, batch);
                    return;
                }
                if (n == 512 && pitch == n && m == 2048) {
                    staticPrompt<8, 8, 2, 8, 4, false, 512>
                        <<<dim3(m / 32, batch / 8), 128, 0, s>>>(a.gpu, x, y, m, batch);
                    return;
                }
            }
            // Both tile shapes divide 256 and 240 exactly.
            if (prefill.staticQ8 && n == 2048 && pitch == n && (m == 12288 || m == 8192)) {
                if (m == 12288)
                    staticPrompt<4, 16, 2, 4, 4, false>
                        <<<dim3(m / 16, batch / 16), 128, 0, s>>>(a.gpu, x, y, m, batch);
                else
                    staticPrompt<8, 8, 1, 8, 4, false>
                        <<<dim3(m / 32, batch / 8), 128, 0, s>>>(a.gpu, x, y, m, batch);
                return;
            }
            dim3 grid(m / 32, batch / 8);
            bool projection = (n == 4096 && m == 2048) || (n == 2048 && m == 512);
            if (batch == 240 && (projection || (n == 2048 && m == 12288))) {
                packedMatrix<8, 8, true, false, 4, 8><<<grid, 128, 0, s>>>(a.gpu, x, y, n, m, pitch, batch);
                return;
            }
            if (projection) {
                packedMatrix<8, 8, true, false, 4, 4><<<grid, 128, 0, s>>>(a.gpu, x, y, n, m, pitch, batch);
                return;
            }
            if (n == 512 && m == 2048) {
                packedMatrix<8, 8, true, false, 4, 0><<<grid, 128, 0, s>>>(a.gpu, x, y, n, m, pitch, batch);
                return;
            }
        }
        // Process four adjacent CTAs across the prompt before advancing
        // to the next weight range. Each stripe is complete for these shapes.
        if (prefill.stripeScratch && prefill.stripes && batch == 256 && m % 128 == 0 && m >= 2048 &&
            n >= 2048 && n <= 8192) {
            packInputs<<<dim3((n + 511) / 512, batch), 128, 0, s>>>(x, prefill.stripeScratch, n,
                                                                    stride ? stride : n);
            packedMatrix<8, 8, true, true, 2, 4>
                <<<dim3(m / 32, batch / 8), 128, 0, s>>>(a.gpu, (C)prefill.stripeScratch, y, n, m, n, batch);
        } else if (prefill.stripes && batch >= 64 && m % 128 == 0 && m >= 2048 && n >= 2048)
            packedMatrix<8, 8, true, false, 2, 4>
                <<<dim3(m / 32, (batch + 7) / 8), 128, 0, s>>>(a.gpu, x, y, n, m, stride ? stride : n, batch);
        else if (prefill.denseScatter && batch >= 64 && m % 8 == 0)
            launchPacked<8, 8, true>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
        else if (prefill.square && batch >= 64 && m % 8 == 0)
            launchPacked<8, 8>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
        else if (prefill.square && batch >= 64 && m == 260)
            launchPacked<4, 12>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
        else if (batch >= 16 && m % 4 == 0)
            launchPacked<4, 8>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
        else if (batch >= 2 && batch <= 8) {
            if (batch == 2)
                launchPacked<1, 2>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
            else if (batch <= 4)
                launchPacked<1, 4>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
            else if (m >= 1024 && !(m % 4))
                launchPacked<4, 8>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
            else
                launchPacked<1, 8>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
        } else
            launchPacked<1, 1>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
        return;
    }
    if (prefill.matrix && a.type == Q8 && batch >= 16 && !ids && !(m % 4)) {
        launchMatrix<4, 4>(s, a.gpu, x, y, n, m, stride ? stride : n, batch);
        return;
    }
    if (prefill.reuse && a.type == Q8 && batch >= 4 && !ids) {
        rowsQ8<8>
            <<<dim3((m + 3) / 4, (batch + 7) / 8), 128, 0, s>>>(a.gpu, x, y, n, m, stride ? stride : n, batch);
        return;
    }
    if (local)
        ids = nullptr;
    dim3 grid((m + 3) / 4, batch, count);
    switch (a.type) {
#define FORMAT(T)                                                                                              \
    case T:                                                                                                    \
        gemv<T><<<grid, 128, 0, s>>>(a.gpu, x, y, n, m, r, ids, count, down, stride ? stride : n);             \
        break
        FORMAT(F32);
        FORMAT(Q8);
        FORMAT(Q4K);
        FORMAT(Q5K);
#ifdef QRAFT_DYNAMIC5S
        FORMAT(IQ4XS);
#endif
        FORMAT(Q6K);
        FORMAT(BF);
#undef FORMAT
    default:
        throw std::runtime_error("unsupported matrix");
    }
}
__device__ inline float lookup(B data, int i) {
    B b = data + (i / 32) * 18;
    return hf(b) * iq[(b[2 + i % 16] >> ((i % 32) / 16 * 4)) & 15];
}
__device__ inline float rawQ8(B data, int i) {
    B block = data + (i / 32) * 34;
    return hf(block) * static_cast<signed char>(block[2 + i % 32]);
}
__device__ inline float embeddingValue(B data, int i) {
    if constexpr (embedType == Q8) return rawQ8(data, i);
    if constexpr (embedType == Q5K) {
        B p = data + (i/256)*176;
        int j = i/32%8, lane = i%32;
        int lo = (p[48 + (j/2)*32 + lane] >> (4*(j%2))) & 15;
        int hi = (p[16 + lane] >> j) & 1;
        return hf(p) * (scale(p+4,j) * (lo+16*hi)) - hf(p+2) * minimum(p+4,j);
    }
    if constexpr (embedType == Q6K) {
        B p = data + (i / 256) * 210;
        int j = i / 32 % 8, lane = i % 32;
        int lo = (p[64*(j/4) + 32*(j%2) + lane] >> (4*(j/2%2))) & 15;
        int hi = (p[128 + 32*(j/4) + lane] >> (2*(j%4))) & 3;
        int scale = reinterpret_cast<const signed char *>(p)[192 + j*2 + lane/16];
        return hf(p + 208) * (scale * (lo + hi*16 - 32));
    }
    return lookup(data, i);
}
__device__ inline float pleValue(B data, int i) {
    if constexpr (pleType == Q51) {
        B p = data + (i / 32) * 24;
        int low = (p[8 + i%16] >> (4*(i/16%2))) & 15;
        int high = (p[4 + i/8%4] >> (i%8)) & 1;
        return hf(p) * (low + 16*high) + hf(p + 2);
    }
    return lookup(data, i);
}
struct Input {
    int pos;
#ifdef QRAFT_DYNAMIC35
    int reserved;
    B token;
#else
    Byte token[embedBytes];
#endif
    Byte ple[16 * pleRowBytes];
};
__global__ void expand(const Input *in, F residual, F ple, Input *position) {
    int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (position && i == 0)
        position[t].pos = in[t].pos;
    float e = embeddingValue(in[t].token, i);
    for (int c = 0; c < 4; c++)
        residual[t * 8192 + c * 2048 + i] = e;
    ple[t * 2048 + i] = pleValue(in[t].ple, i);
}
__global__ void norm(C x, C w, F out, int n, int groups) {
    int t = blockIdx.x, base = t * n, off = (t % groups) * n;
    float sum = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        sum += x[base + j] * x[base + j];
    float r = rsqrtf(reduce(sum) / n + 1e-6f);
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        out[base + j] = x[base + j] * r * w[off + j];
}
__global__ void activate(F x, int stride) {
    int i = blockIdx.x * stride + threadIdx.x;
    x[i] = silu(x[i] * .25f);
}
__global__ void mix(C normalized, C gate, F out) {
    int i = threadIdx.x + 256 * blockIdx.x, t = blockIdx.y;
    float v = 0;
    for (int c = 0; c < 4; c++) {
        int k = t * 8192 + c * 2048 + i;
        v += normalized[k] * sig(gate[k]);
    }
    out[t * 2048 + i] = v * .25f;
}
__global__ void inject(F res, C val, C lo) {
    int i = threadIdx.x + 256 * blockIdx.x, t = blockIdx.y;
    res[t * 8192 + i] += val[t * 2048 + i % 2048] * (2.f * sig(.25f * lo[t * 260 + 256 + i / 2048]));
}
__global__ void pleGate(F res, C key, C val, C wk, C wq, C wc, F tmp) {
    int t = blockIdx.x / 4, k = blockIdx.x * 2048, o = k % 8192;
    float a = 0, b = 0, z = 0;
    for (int j = threadIdx.x; j < 2048; j += 256) {
        float x = key[k + j], y = res[k + j];
        a += x * x;
        b += y * y;
        z += x * wk[o + j] * y * wq[o + j];
    }
    float u = rsqrtf(reduce(a) / 2048 + 1e-6f);
    float v = rsqrtf(reduce(b) / 2048 + 1e-6f);
    float dot = reduce(z) * u * v * rsqrtf(2048.f);
    float gate = sig(dot == 0 ? 0.f : copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
    float ss = 0;
    for (int j = threadIdx.x; j < 2048; j += 256) {
        float x = val[t * 2048 + j] * gate;
        res[k + j] += x;
        ss += x * x;
    }
    float inv = rsqrtf(reduce(ss) / 2048 + 1e-6f);
    for (int j = threadIdx.x; j < 2048; j += 256)
        tmp[k + j] = val[t * 2048 + j] * gate * inv * wc[o + j];
}
template <int D> __global__ void convolution(F in, F out, F hist, const void *w, int batch) {
    int j = threadIdx.x + blockIdx.x * 256;
    float h[3 * D], f[4];
    for (int i = 0; i < 3 * D; i++)
        h[i] = hist[i * 8192 + j];
    for (int i = 0; i < 4; i++)
        f[i] = D == 3 ? __half2float(((const half *)w)[j * 4 + i]) : ((C)w)[j * 4 + i];
    for (int t = 0; t < batch; t++) {
        int idx = t * (D == 3 ? 8192 : 12288) + j;
        float x = in[idx], v = silu(h[0] * f[0] + h[D] * f[1] + h[D * 2] * f[2] + x * f[3]);
        if constexpr (D == 3)
            out[idx] += v;
        else
            out[idx] = v;
        for (int i = 0; i < 3 * D - 1; i++)
            h[i] = h[i + 1];
        h[3 * D - 1] = x;
    }
    for (int i = 0; i < 3 * D; i++)
        hist[i * 8192 + j] = h[i];
}
// Decode one position, keeping each normalized head in one CTA and
// updating the three causal history rows before overwriting x.
__global__ void prepareOne(F x, F ba, F history, C kernel, C A, C bias) {
    int l = threadIdx.x, h = blockIdx.x, j = h * 128 + l;
    float v = x[j], p = history[j], q = history[8192 + j], r = history[16384 + j];
    C k = kernel + 4 * j;
    float a = silu(p * k[0] + q * k[1] + r * k[2] + v * k[3]);
    history[j] = q;
    history[8192 + j] = r;
    history[16384 + j] = v;
    if (h < 32) {
        a = a * rsqrtf(reduce(a * a) + 1e-6f) * (h < 16 ? rsqrtf(128.f) : 1.f);
        if (!l) {
            float z = ba[32 + h] + bias[h];
            ba[h] = sig(ba[h]);
            ba[32 + h] = expf(A[h] * (z > 20 ? z : log1pf(expf(z))));
        }
    }
    x[j] = a;
}
__global__ void prepare(F x, F ba, C A, C bias) {
    int t = blockIdx.y, h = blockIdx.x, l = threadIdx.x;
    F p = x + t * 12288 + h * 128;
    float a = p[l], inv = rsqrtf(reduce(a * a) + 1e-6f);
    p[l] = a * inv * (h < 16 ? rsqrtf(128.f) : 1.f);
    if (!l) {
        F b = ba + t * 64 + h;
        float v = b[32] + bias[h];
        b[0] = sig(b[0]);
        b[32] = expf(A[h] * (v > 20 ? v : log1pf(expf(v))));
    }
}
// Raw projections and the three rows saved at block entry stay immutable.
// Each (position, head) CTA can read all four causal taps independently.
// Only the final position publishes the new history, even on a short replay.
__global__ void prepareJournal(C raw, C beta, C before, F history, C kernel, C A, C bias, F x, F ba) {
    int t = blockIdx.y, h = blockIdx.x, l = threadIdx.x, j = h * 128 + l;
    int i = t * 12288 + j;
    float p = t < 3 ? before[t * 8192 + j] : raw[i - 3 * 12288];
    float q = t < 2 ? before[(t + 1) * 8192 + j] : raw[i - 2 * 12288];
    float r = t < 1 ? before[2 * 8192 + j] : raw[i - 12288];
    float v = raw[i];
    C k = kernel + 4 * j;
    float a = silu(p * k[0] + q * k[1] + r * k[2] + v * k[3]);
    if (t + 1 == gridDim.y) {
        history[j] = q;
        history[8192 + j] = r;
        history[16384 + j] = v;
    }
    if (h < 32)
        a = a * rsqrtf(reduce(a * a) + 1e-6f) * (h < 16 ? rsqrtf(128.f) : 1.f);
    x[i] = a;
    if (j < 32) {
        int b = t * 64 + j;
        float z = beta[b + 32] + bias[j];
        ba[b] = sig(beta[b]);
        ba[b + 32] = expf(A[j] * (z > 20 ? z : log1pf(expf(z))));
    }
}
__device__ __forceinline__ void deltaRows(C x, C ba, C src, F dst, F out, int batch) {
    int i = blockIdx.x * 4 + threadIdx.x / 32, h = i / 128, l = threadIdx.x % 32;
    C mem = src + i * 128 + l;
    float v[4];
    for (int j = 0; j < 4; j++)
        v[j] = mem[j * 32];
    for (int t = 0; t < batch; t++) {
        C q = x + t * 12288 + (h % 16) * 128 + l, k = q + 2048;
        float pred = 0, y = 0;
        for (int j = 0; j < 4; j++) {
            v[j] *= ba[t * 64 + h + 32];
            pred += v[j] * k[j * 32];
        }
        float error = (x[t * 12288 + 4096 + i] - warpSum(pred)) * ba[t * 64 + h];
        for (int j = 0; j < 4; j++) {
            v[j] += error * k[j * 32];
            y += v[j] * q[j * 32];
        }
        y = warpSum(y);
        if (!l)
            out[t * 4096 + i] = y;
    }
    for (int j = 0; j < 4; j++)
        dst[i * 128 + l + j * 32] = v[j];
}
__global__ void delta(C x, C ba, F state, F out, int batch) {
    deltaRows(x, ba, state, state, out, batch);
}
template <bool Speculative>
__global__ void bankDelta(C x, C ba, F primary, F alternate, F out, int batch, const Byte *active) {
    bool second = *active != 0;
    F src = second ? alternate : primary;
    F dst = second ? primary : alternate;
    deltaRows(x, ba, src, Speculative ? dst : src, out, batch);
}
template<bool Packed = false>
__global__ void gated(F y, C x, C w, F packed = nullptr) {
    int l = threadIdx.x, i = blockIdx.x * 128 + l;
    float a = y[i], inv = rsqrtf(reduce(a * a) / 128 + 1e-6f);
    float v = a * inv * w[l] * sig(x[(i / 4096) * 12288 + 8192 + i % 4096]);
    if constexpr (Packed)
        packed[blockIdx.x * 128 + (l & 31) * 4 + (l >> 5)] = v;
    else
        y[i] = v;
}
__global__ void route(C logits, int *chosen, F weights) {
    int t = blockIdx.x, i = threadIdx.x;
    __shared__ float a[256];
    __shared__ int b[256];
    float v = logits[t * 256 + i];
    for (int k = 0; k < 8; k++) {
        a[i] = v;
        b[i] = i;
        __syncthreads();
        for (int d = 128; d; d /= 2) {
            if (i < d && (a[i + d] > a[i] || (a[i + d] == a[i] && b[i + d] < b[i]))) {
                a[i] = a[i + d];
                b[i] = b[i + d];
            }
            __syncthreads();
        }
        if (i == b[0])
            v = -INFINITY;
        if (!i) {
            chosen[t * 8 + k] = b[0];
            weights[t * 8 + k] = a[0];
        }
        __syncthreads();
    }
    if (!i) {
        F p = weights + t * 8;
        float maxv = p[0], sum = 0;
        for (int j = 0; j < 8; j++) {
            p[j] = expf(p[j] - maxv);
            sum += p[j];
        }
        for (int j = 0; j < 8; j++)
            p[j] /= sum;
    }
}
__global__ void swiglu(F gate, C up) {
    int i = blockIdx.x * 256 + threadIdx.x;
    gate[i] = silu(gate[i]) * up[i];
}
__global__ void weighted(C routed, C w, C shared, C sg, F y) {
    int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    float z = sig(sg[t]) * shared[t * 2048 + i];
    for (int j = 0; j < 8; j++)
        z += w[t * 8 + j] * routed[(t * 8 + j) * 2048 + i];
    y[t * 2048 + i] = z;
}
struct MaxPair {
    float value;
    int id;
};
__device__ inline MaxPair better(MaxPair a, MaxPair b) {
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}
__device__ inline MaxPair warpBest(MaxPair z) {
    for (int k = 16; k; k /= 2) {
        MaxPair other{__shfl_xor_sync(0xffffffff, z.value, k), __shfl_xor_sync(0xffffffff, z.id, k)};
        z = better(z, other);
    }
    return z;
}
template <bool Final> __global__ void maximum(C x, MaxPair *partial) {
    int i = blockIdx.x * 256 + threadIdx.x;
    MaxPair best{-INFINITY, INT_MAX};
    if constexpr (Final)
        best = partial[i];
    else
        for (int j = i; j < 248320; j += 65536)
            best = better(best, {x[j], j});
    __shared__ MaxPair tmp[8];
    best = warpBest(best);
    if (threadIdx.x % 32 == 0)
        tmp[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x < 32) {
        MaxPair z = threadIdx.x < 8 ? tmp[threadIdx.x] : MaxPair{-INFINITY, INT_MAX};
        z = warpBest(z);
        if (!threadIdx.x)
            partial[blockIdx.x] = z;
    }
}
// 248320 logits split evenly into 1940 or 485 partitions. Each sends its
// three largest entries plus an upper bound on every omitted score.
template <int Rows = 128, bool Batched = false> __global__ void candidates(C logits, MaxPair *out) {
    if constexpr (Batched) {
        logits += blockIdx.y * 248320;
        out += blockIdx.y * (248320 / Rows) * 4;
    }
    static_assert(Rows == 128 || Rows == 512);
    // Interleave partitions so contiguous runs of related vocabulary IDs
    // cannot crowd out several high-scoring candidates in one block.
    int i = threadIdx.x, id = blockIdx.x + (248320 / Rows) * i;
    __shared__ MaxPair best[Rows / 32], winner;
    MaxPair entry{logits[id], id};
    for (int round = 0; round < 4; round++) {
        MaxPair a = warpBest(entry);
        if (!(i & 31))
            best[i / 32] = a;
        __syncthreads();
        if (i < 32) {
            MaxPair v = warpBest(i < Rows / 32 ? best[i] : MaxPair{-INFINITY, INT_MAX});
            if (!i)
                out[blockIdx.x * 4 + round] = winner = v;
        }
        __syncthreads();
        if (id == winner.id)
            entry.value = -INFINITY;
        __syncthreads();
    }
}
__global__ void gatherExperts(const uint4 *src, uint4 *dst, const int *ids, int words) {
    const int slot = blockIdx.y;
    const int expert = ids[slot];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
        dst[slot * words + i] = src[expert * words + i];
}
