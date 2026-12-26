#include "../src/engine.cuh"
#include "../src/mixer.cuh"
#include "chain.cuh"
#include <random>
#include <cstdio>
#include <cuda_profiler_api.h>
__global__ void referenceNorm(C res, F dest, C value, C low, C weight, F y, B next = nullptr,
                              unsigned *sink = nullptr) {
    // Optional independent CTAs read one word per sector of the long
    // mixer projection during normalization. The checksum is diagnostic.
    if (blockIdx.x >= 4) {
        int j = (blockIdx.x - 4) * 256 + threadIdx.x;
        unsigned v = j < 260 * 8192 * 17 / 16 / 32 ? __ldcg(((const unsigned *)next) + j * 8) : 0;
        unsigned x = __reduce_xor_sync(0xffffffff, v);
        if (!(threadIdx.x & 31))
            sink[j / 32] = x;
        return;
    }
    int base = blockIdx.x * 2048, i = threadIdx.x;
    float gate = 2.f * sig(.25f * low[256 + blockIdx.x]);
    float v[8], sum = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int j = i + k * 256;
        v[k] = res[base + j] + value[j] * gate;
        dest[base + j] = v[k];
        sum += v[k] * v[k];
    }
    float r = rsqrtf(reduce(sum) / 2048 + 1e-6f);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int j = base + i + k * 256;
        y[j] = v[k] * r * weight[j];
    }
}
// Use independent data across layers, with the same stream of pointers
// and exactly the same arithmetic in the control and each candidate.
constexpr int planes = 40, weightBytes = 260 * 8192 * 17 / 16;
int main(int argc, char **argv) try {
    size_t available, total;
    CHECK(cudaMemGetInfo(&available, &total));
    require(available > 20ull * 1024 * MiB, "GPU busy");
    Arena a;
    a.alloc(260 * MiB);
    auto w = a.get<Byte>(planes * weightBytes);
    auto raw = a.get<Byte>(weightBytes);
    F src = a.get<float>(planes * 8192), val = a.get<float>(planes * 2048), lo = a.get<float>(planes * 260),
      gamma = a.get<float>(planes * 8192);
    constexpr int width = 8192 * 2 + 260;
    F out = a.get<float>(planes * width);
    vector<float> input(planes * 8192), gold(planes * width), test(planes * width);
    std::mt19937 rng(4414);
    auto fill = [&](F ptr, int n) {
        for (float &x : input)
            x = (int(rng() % 71337) - 35668) / 28873.f;
        CHECK(cudaMemcpy(ptr, input.data(), 4 * n * planes, cudaMemcpyHostToDevice));
    };
    fill(src, 8192);
    fill(val, 2048);
    fill(lo, 260);
    fill(gamma, 8192);
    Weights model("C:/models/Qwen4-35B-A3B");
    for (int i = 0; i < planes; i++) {
        auto &d = model.a.tensors.at("blk." + std::to_string(i) + ".hc_attn_down_inject.weight");
        require(d.type == Q8 && d.bytes == weightBytes, "shape");
        CHECK(cudaMemcpy(raw, d.host, weightBytes, cudaMemcpyHostToDevice));
        packQ8<<<260 * 8, 256>>>(raw, w + weightBytes * i, 260 * 64);
    }
    CHECK(cudaDeviceSynchronize());
    if (argc > 1) {
        auto &up = model.a.tensors.at("blk.0.hc_attn_up.weight");
        require(up.type == Q8 && up.bytes == 8192 * 256 * 17 / 16, "mixer up shape");
        auto p = a.get<Byte>(up.bytes);
        CHECK(cudaMemcpy(raw, up.host, up.bytes, cudaMemcpyHostToDevice));
        packQ8<<<2048, 256>>>(raw, p, 8192 * 2);
        CHECK(cudaDeviceSynchronize());
        CHECK((cudaFuncSetAttribute(teamDown<4, 4, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 67584)));
        bool wide = string(argv[1]) == "vector";
        if (wide)
            CHECK((cudaFuncSetAttribute(teamDown<4, 4, 64, false, 4>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, 67584)));
        CHECK(cudaProfilerStart());
        if (wide)
            teamDown<4, 4, 64, false, 4>
                <<<65, 256, 67584>>>(w, src, val, lo, gamma, out, out + 8192, out + 16384);
        else
            teamDown<4, 4, 64><<<65, 1024, 67584>>>(w, src, val, lo, gamma, out, out + 8192, out + 16384);
        hcMix<<<2048, 128>>>(p, out + 16384, out + 8192, out + width);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return 0;
    }
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    auto run = [&](const char *label, auto op, bool reference = false) {
        CHECK(cudaMemset(out, 0, 4 * gold.size()));
        CHECK(cudaDeviceSynchronize());
        cudaGraph_t g;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < planes; i++) {
            F next = out + i * width, y = next + 8192, low = y + 8192;
            op(w + i * weightBytes, src + i * 8192, val + i * 2048, lo + i * 260, gamma + i * 8192, next, y,
               low);
        }
        CHECK(cudaStreamEndCapture(s, &g));
        cudaGraphExec_t exec;
        CHECK(cudaGraphInstantiate(&exec, g, 0));
        CHECK(cudaGraphLaunch(exec, s));
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaMemcpy(test.data(), out, test.size() * 4, cudaMemcpyDeviceToHost));
        if (reference)
            gold = test;
        if (memcmp(test.data(), gold.data(), 4 * test.size())) {
            int diffs = 0;
            for (int j = 0; j < int(test.size()); j++) {
                if (memcmp(&test[j], &gold[j], 4) && diffs++ < 6)
                    fprintf(stderr, "%s plane=%d offset=%d ref=%.9g candidate=%.9g\n", label, j / width,
                            j % width, gold[j], test[j]);
            }
            throw std::runtime_error("different results " + std::to_string(diffs));
        }
        cudaEvent_t start, end;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&end));
        vector<float> times;
        for (int j = 0; j < 7; j++) {
            CHECK(cudaEventRecord(start, s));
            for (int i = 0; i < 30; i++)
                CHECK(cudaGraphLaunch(exec, s));
            CHECK(cudaEventRecord(end, s));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, end));
            times.push_back(ms * 1000 / (30 * planes));
        }
        std::sort(times.begin(), times.end());
        printf("%s equal=%zu median_us=%.4f min=%.4f max=%.4f\n", label, test.size(), times[3], times[0],
               times[6]);
        fflush(stdout);
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(end));
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(g));
    };
    auto scratch = a.get<unsigned>(8192);
    auto control = [&](B w, C r, C v, C p, C g, F dst, F y, F l) {
        referenceNorm<<<281, 256, 0, s>>>(r, dst, v, p, g, y, w, scratch);
        wideDown<260><<<130, 64, 0, s>>>(w, y, l);
    };
    run("control", control, true);
#define TEST(U, A)                                                                                             \
    {                                                                                                          \
        constexpr int bytes = A ? 67584 : 32768;                                                               \
        CHECK((cudaFuncSetAttribute(mixerDown<U, A>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)));    \
        run("mixer" #U#A, [&](B w, C r, C v, C p, C g, F dst, F y, F l) {                                      \
            mixerDown<U, A><<<65, 256, bytes, s>>>(w, r, v, p, g, dst, y, l);                                  \
        });                                                                                                    \
    }
    TEST(64, true);
#define TEAM(T, R, U)                                                                                          \
    {                                                                                                          \
        constexpr int bytes = 32768 + R * 8704;                                                                \
        CHECK((cudaFuncSetAttribute(teamDown<T, R, U>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)));  \
        run("team" #T "rows" #R "U" #U, [&](B w, C r, C v, C p, C g, F dst, F y, F l) {                        \
            teamDown<T, R, U><<<(260 + R - 1) / R, 256 * T, bytes, s>>>(w, r, v, p, g, dst, y, l);             \
        });                                                                                                    \
    }
    TEAM(2, 4, 16);
    TEAM(2, 4, 32);
    TEAM(2, 4, 64);
    TEAM(4, 4, 16);
    TEAM(4, 4, 32);
    TEAM(4, 4, 64);
    TEAM(2, 2, 64);
#define SEG(A, E)                                                                                              \
    {                                                                                                          \
        constexpr int bytes = A ? 67584 : 32768;                                                               \
        CHECK((cudaFuncSetAttribute(segmentDown<A, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)));  \
        run("segments async" #A " expand" #E, [&](B w, C r, C v, C p, C g, F dst, F y, F l) {                  \
            segmentDown<A, E><<<65, 1024, bytes, s>>>(w, r, v, p, g, dst, y, l);                               \
        });                                                                                                    \
    }
    SEG(true, false);
    SEG(false, false);
    SEG(true, true);
    SEG(false, true);
#undef SEG
    TEAM(2, 6, 32);
    TEAM(4, 6, 32);
#define VEC(T, R, U)                                                                                           \
    {                                                                                                          \
        constexpr int bytes = 32768 + R * 8704;                                                                \
        CHECK((cudaFuncSetAttribute(teamDown<T, R, U, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,      \
                                    bytes)));                                                                  \
        run("vector" #T "rows" #R "U" #U, [&](B w, C r, C v, C p, C g, F dst, F y, F l) {                      \
            teamDown<T, R, U, true><<<(260 + R - 1) / R, 256 * T, bytes, s>>>(w, r, v, p, g, dst, y, l);       \
        });                                                                                                    \
    }
    VEC(4, 4, 16);
    VEC(4, 4, 32);
    VEC(4, 4, 64);
    VEC(4, 5, 64);
    VEC(4, 6, 64);
    TEAM(4, 4, 64);
    auto packed = [&](auto n) {
        enum { W = decltype(n)::value };
        CHECK((cudaFuncSetAttribute(teamDown<4, 4, 64, false, W>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    67584)));
        run(W == 2 ? "width2" : "width4", [&](B w, C r, C v, C p, C g, F dst, F y, F l) {
            teamDown<4, 4, 64, false, W><<<65, 1024 / W, 67584, s>>>(w, r, v, p, g, dst, y, l);
        });
    };
    packed(std::integral_constant<int, 2>{});
    packed(std::integral_constant<int, 4>{});
    CHECK((cudaFuncSetAttribute(chainDown<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768)));
    run("chain2-false", [&](B w, C r, C v, C p, C g, F dst, F y, F l) {
        chainDown<2, false><<<65, 256, 32768, s>>>(w, r, v, p, g, dst, y, l);
    });
    CHECK((cudaFuncSetAttribute(chainDown<2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 67584)));
    run("chain2-true", [&](B w, C r, C v, C p, C g, F dst, F y, F l) {
        chainDown<2, true><<<65, 256, 67584, s>>>(w, r, v, p, g, dst, y, l);
    });
    CHECK((cudaFuncSetAttribute(chainDown<4, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768)));
    run("chain4-false", [&](B w, C r, C v, C p, C g, F dst, F y, F l) {
        chainDown<4, false><<<65, 512, 32768, s>>>(w, r, v, p, g, dst, y, l);
    });
    CHECK((cudaFuncSetAttribute(chainDown<4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 67584)));
    run("chain4-true", [&](B w, C r, C v, C p, C g, F dst, F y, F l) {
        chainDown<4, true><<<65, 512, 67584, s>>>(w, r, v, p, g, dst, y, l);
    });
    packed(std::integral_constant<int, 4>{});
    TEAM(4, 4, 64);
    run("control", control);
    // Reuse the weight region once the last down projection has finished.
    for (int i = 0; i < planes; i++) {
        auto &up = model.a.tensors.at("blk." + std::to_string(i) + ".hc_attn_up.weight");
        require(up.type == Q8 && up.bytes == 8192 * 256 * 17 / 16, "up layout");
        CHECK(cudaMemcpy(raw, up.host, up.bytes, cudaMemcpyHostToDevice));
        packQ8<<<2048, 256>>>(raw, w + weightBytes * i, 8192 * 2);
    }
    CHECK(cudaDeviceSynchronize());
    auto up = [&](B p, C x, C, C l, C, F dst, F, F) { hcMix<<<2048, 128, 0, s>>>(p, l, x, dst); };
    run("up", up, true);
    run("upWarp", [&](B p, C x, C, C l, C, F dst, F, F) { mixWarp<<<512, 128, 0, s>>>(p, l, x, dst); });
    run("upW4C1",
        [&](B p, C x, C, C l, C, F dst, F, F) { parallelMix<4, 1><<<2048 / 1, 128, 0, s>>>(p, l, x, dst); });
    run("upW4C2",
        [&](B p, C x, C, C l, C, F dst, F, F) { parallelMix<4, 2><<<2048 / 2, 256, 0, s>>>(p, l, x, dst); });
    run("upW2C1",
        [&](B p, C x, C, C l, C, F dst, F, F) { parallelMix<2, 1><<<2048 / 1, 64, 0, s>>>(p, l, x, dst); });
    run("upW2C2",
        [&](B p, C x, C, C l, C, F dst, F, F) { parallelMix<2, 2><<<2048 / 2, 128, 0, s>>>(p, l, x, dst); });
    run("upW2C4",
        [&](B p, C x, C, C l, C, F dst, F, F) { parallelMix<2, 4><<<2048 / 4, 256, 0, s>>>(p, l, x, dst); });
    run("upW1C2",
        [&](B p, C x, C, C l, C, F dst, F, F) { parallelMix<1, 2><<<2048 / 2, 64, 0, s>>>(p, l, x, dst); });
    run("upW1C4",
        [&](B p, C x, C, C l, C, F dst, F, F) { parallelMix<1, 4><<<2048 / 4, 128, 0, s>>>(p, l, x, dst); });
    run("upW1C8",
        [&](B p, C x, C, C l, C, F dst, F, F) { parallelMix<1, 8><<<2048 / 8, 256, 0, s>>>(p, l, x, dst); });
    run("up", up);
    CHECK(cudaStreamDestroy(s));
} catch (const std::exception &ex) {
    fprintf(stderr, "%s\n", ex.what());
    return 1;
}