#include "../src/engine.cuh"
#include <random>
#include <array>

// Load the 16 signed codes per lane once, then reuse each coefficient
// for the positions owned by the warp. Keep the 256-term accumulation.
template <int Group, int Unroll, int Stripe, bool Center>
__global__ void mixLow(B w, const float4 *__restrict__ x, F low, int batch) {
    int index = blockIdx.y * gridDim.x + blockIdx.x;
    int group = index / (Stripe * gridDim.y) * Stripe + index % Stripe;
    int first = (index / Stripe % gridDim.y) * Group;
    int row = (group * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    auto sc = reinterpret_cast<const uint4 *>(w + 260 * 8192) + row * 32;
    float sums[Group] = {};
#pragma unroll Unroll
    for (int i = 0; i < 16; i++) {
        uint4 q = reinterpret_cast<const uint4 *>(w)[row * 512 + i * 32 + lane];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto d = sc[2 * i + j / 2];
            uint2 p = j & 1 ? make_uint2(d.z, d.w) : make_uint2(d.x, d.y);
            unsigned code = j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w;
            char4 z;
            memcpy(&z, &code, 4);
            float weight[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if constexpr (Center)
                    weight[k] =
                        __uint_as_float(__byte_perm(0x4b000000u, code ^ 0x80808080u, 0x3004u + k)) - 8388736.f;
                else
                    weight[k] = float(k == 0 ? z.x : k == 1 ? z.y : k == 2 ? z.z : z.w);
            }
#pragma unroll
            for (int t = 0; t < Group; ++t) {
                auto a = x[min(first + t, batch - 1) * 2048 + (4 * i + j) * 32 + lane];
                sums[t] += a.x * __half2float(__ushort_as_half(p.x & 65535)) * weight[0];
                sums[t] += a.y * __half2float(__ushort_as_half(p.x >> 16)) * weight[1];
                sums[t] += a.z * __half2float(__ushort_as_half(p.y & 65535)) * weight[2];
                sums[t] += a.w * __half2float(__ushort_as_half(p.y >> 16)) * weight[3];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Group; ++t) {
        float v = warpSum(sums[t]);
        if (!lane && first + t < batch)
            low[(first + t) * 260 + row] = row < 256 ? silu(v * .25f) : v;
    }
}

constexpr int planes = 32;
static void product(cudaStream_t s, int mode, B w, C low, C x, F y, int b) {
    switch (mode) {
    case 0:
        switch (b) {
        case 1:
            return parallelMix<2, 2><<<1024, 128, 0, s>>>(w, low, x, y);
        case 2:
            return blockMix<2><<<128, 128, 0, s>>>(w, low, x, y);
        case 3:
            return blockMix<4, false, 3><<<256, 128, 0, s>>>(w, low, x, y);
        case 4:
            return blockMix<4><<<256, 128, 0, s>>>(w, low, x, y);
        case 6:
            return blockMix<8, false, 6><<<512, 128, 0, s>>>(w, low, x, y);
        case 8:
            return blockMix<8><<<512, 128, 0, s>>>(w, low, x, y);
        default:
            throw std::runtime_error("width");
        }
#define ROW(K, P, C, F, B)                                                                                     \
    case K:                                                                                                    \
        return launchMixRows<P, C, F, B>(s, w, low, x, y, b)
        ROW(1, 1, 1, 0, 128);
        ROW(2, 1, 1, 1, 128);
        ROW(3, 1, 2, 1, 128);
        ROW(4, 1, 4, 1, 64);
        ROW(5, 1, 8, 1, 64);
        ROW(6, 2, 1, 1, 128);
        ROW(7, 2, 2, 1, 64);
        ROW(8, 2, 4, 1, 128);
        ROW(9, 2, 1, 0, 128);
        ROW(10, 3, 1, 1, 128);
        ROW(11, 3, 2, 1, 64);
        ROW(12, 4, 1, 1, 128);
        ROW(13, 4, 1, 1, 64);
        ROW(14, 4, 2, 1, 128);
        ROW(15, 4, 2, 1, 64);
        ROW(16, 6, 1, 1, 128);
        ROW(17, 6, 1, 1, 64);
        ROW(18, 8, 1, 1, 128);
        ROW(19, 8, 1, 1, 64);
#undef ROW
    default:
        throw std::runtime_error("mode");
    }
}
static void project(cudaStream_t s, int mode, B w, const float4 *x, F y, int b) {
    switch (mode) {
    case 0:
        if (b >= 4)
            laneHC<5, 8, 13, 2><<<dim3(65, b / 2), 256, 0, s>>>(w, w, x, y);
        else
            laneHC<5, 8, 13><<<dim3(65, b), 128, 0, s>>>(w, w, x, y);
        return;
#define ROW(K, G, U, S, C, B)                                                                                  \
    case K:                                                                                                    \
        return mixLow<G, U, S, C><<<dim3(260 / (B / 32), (b + G - 1) / G), B, 0, s>>>(w, x, y, b)
        ROW(1, 1, 4, 13, true, 128);
        ROW(2, 1, 8, 13, true, 128);
        ROW(3, 2, 1, 13, false, 128);
        ROW(4, 2, 2, 13, false, 128);
        ROW(5, 2, 4, 13, false, 128);
        ROW(6, 2, 8, 13, false, 128);
        ROW(7, 2, 2, 13, true, 128);
        ROW(8, 2, 4, 13, true, 128);
        ROW(9, 2, 4, 13, false, 64);
        ROW(10, 2, 8, 13, false, 64);
        ROW(11, 2, 4, 1, false, 128);
        ROW(12, 3, 2, 13, false, 64);
        ROW(13, 3, 4, 13, false, 64);
        ROW(14, 4, 2, 13, false, 64);
        ROW(15, 4, 4, 13, false, 64);
#undef ROW
    default:
        throw std::runtime_error("mode");
    }
}

static void bench(Weights &model, bool up, int order) {
    Arena a;
    constexpr int maxWidth = 8;
    int m = up ? 8192 : 260, n = up ? 256 : 8192;
    int elements = up ? 2048 : 260;
    size_t bytes = m * n * 17 / 16;
    a.alloc(145 * MiB);
    auto raw = a.get<Byte>(bytes);
    auto w = a.get<Byte>(planes * bytes);
    auto x = a.get<float>(8192 * maxWidth);
    auto vec = a.get<float4>(2048 * maxWidth);
    auto low = a.get<float>(260 * maxWidth);
    auto y = a.get<float>(size_t(planes) * elements * maxWidth);
    std::mt19937 rng(62157 + order);
    vector<float> init(8192 * maxWidth);
    for (auto &v : init)
        v = float(int(rng() % 131071) - 65535) / 40341.f;
    CHECK(cudaMemcpy(x, init.data(), init.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(low, init.data() + 4096, 260 * maxWidth * 4, cudaMemcpyHostToDevice));
    packInputs<<<dim3(16, maxWidth), 128>>>(x, vec, 8192, 8192);
    for (int i = 0; i < planes; ++i) {
        auto name = "blk." + std::to_string(1 + i) + (order ? ".hc_ffn_" : ".hc_attn_");
        auto &t = model.a.tensors.at(name + (up ? "up.weight" : "down_inject.weight"));
        require(t.type == Q8 && t.cols == n && t.rows == m && t.bytes == bytes, "HC matrix");
        CHECK(cudaMemcpy(raw, t.host, bytes, cudaMemcpyHostToDevice));
        packQ8<<<m * n / 1024, 256>>>(raw, w + i * bytes, m * n / 128);
        if (!up)
            laneInPlace<<<m * 8, 64>>>(w + i * bytes);
    }
    CHECK(cudaDeviceSynchronize());
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    for (int b : {1, 2, 3, 4, 6, 8}) {
        if (!up && b == 1)
            continue; // Scalar projection and injection share a different kernel.
        int modes = up ? (b == 1   ? 6
                          : b == 2 ? 10
                          : b == 3 ? 12
                          : b == 4 ? 16
                          : b == 6 ? 18
                                   : 20)
                       : (b == 2   ? 12
                          : b == 3 ? 14
                                   : 16);
        vector<cudaGraphExec_t> graphs(modes);
        vector<vector<float>> times(modes);
        vector<float> check(planes * elements * b), gold;
        for (int k = 0; k < modes; ++k) {
            cudaGraph_t graph;
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < planes; ++i) {
                auto dest = y + i * elements * b;
                if (up)
                    product(s, k, w + i * bytes, low, x, dest, b);
                else
                    project(s, k, w + i * bytes, vec, dest, b);
            }
            CHECK(cudaStreamEndCapture(s, &graph));
            CHECK(cudaGraphInstantiate(&graphs[k], graph, 0));
            CHECK(cudaGraphDestroy(graph));
            CHECK(cudaMemsetAsync(y, 0xff, check.size() * 4, s));
            CHECK(cudaGraphLaunch(graphs[k], s));
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(check.data(), y, check.size() * 4, cudaMemcpyDeviceToHost));
            if (!k) {
                for (auto v : check)
                    require(std::isfinite(v), "nonfinite reference");
                gold = check;
            } else if (memcmp(gold.data(), check.data(), check.size() * 4)) {
                fprintf(stderr, "bad up=%d width=%d mode=%d\n", up, b, k);
                throw std::runtime_error("mixer mismatch");
            }
        }
        for (int pass = 0; pass < 12; ++pass)
            for (int j = 0; j < modes; ++j) {
                int k = (pass + order) % 2 ? modes - 1 - j : j;
                CHECK(cudaEventRecord(start, s));
                CHECK(cudaGraphLaunch(graphs[k], s));
                CHECK(cudaEventRecord(end, s));
                CHECK(cudaEventSynchronize(end));
                float ms;
                CHECK(cudaEventElapsedTime(&ms, start, end));
                times[k].push_back(1000 * ms / planes);
            }
        for (int k = 0; k < modes; ++k) {
            auto &v = times[k];
            std::sort(v.begin(), v.end());
            printf("%d,%s,%d,%d,%zu,%.6f\n", order, up ? "mix" : "down", b, k, check.size(),
                   (v[5] + v[6]) * .5);
            CHECK(cudaGraphExecDestroy(graphs[k]));
        }
        fflush(stdout);
    }
    CHECK(cudaStreamDestroy(s));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}
int main() try {
    Weights w("C:/models/Qwen4-35B-A3B");
    puts("order,stage,width,mode,exact,median_us");
    for (int order : {0, 1}) {
        bench(w, false, order);
        bench(w, true, order);
    }
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
