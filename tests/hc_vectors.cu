// Compare the full post-injection normalization and projection at verification widths.
// The output for blockMix remains available in its original order.
#include "../src/engine.cuh"
#include <random>
#include <array>
#include <cuda_profiler_api.h>

void bench(Weights &model, int b, bool profile) {
    Arena a;
    a.alloc(120 * MiB);
    constexpr int planes = 32, bytes = 260 * 8192 * 17 / 16;
    auto w = a.get<Byte>(planes * bytes), raw = a.get<Byte>(bytes);
    F res = a.get<float>(b * 8192), value = a.get<float>(b * 2048), prev = a.get<float>(b * 260),
      gamma = a.get<float>(8192);
    F normed = a.get<float>(b * 8192), low = a.get<float>(b * 260);
    auto vec = a.get<float4>(b * 2048);
    std::mt19937 rng(7508);
    vector<float> init(b * 8192);
    for (auto &v : init)
        v = float(int(rng() % 14681) - 7448) / 16287;
    CHECK(cudaMemcpy(value, init.data(), b * 2048 * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(prev, init.data(), b * 260 * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gamma, init.data(), 8192 * 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < planes; i++) {
        auto &q = model.a.tensors.at("blk." + std::to_string(i) + ".hc_attn_down_inject.weight");
        require(q.type == Q8 && q.bytes == bytes, "shape");
        CHECK(cudaMemcpy(raw, q.host, bytes, cudaMemcpyHostToDevice));
        packQ8<<<260 * 8, 256>>>(raw, w + i * bytes, 260 * 64);
    }
    CHECK(cudaDeviceSynchronize());
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    auto run = [&](int mode, int i) {
        auto p = w + i * bytes;
        if (!mode) {
            blockInjectNorm<<<dim3(4, b), 256, 0, s>>>(res, value, prev, gamma, normed);
            wideDown<260><<<dim3(130, b), 64, 0, s>>>(p, normed, low);
            return;
        }
        injectPack<<<dim3(4, b), 256, 0, s>>>(res, value, prev, gamma, normed, vec);
#ifdef HC_GROUPS
#define GROUP(M,U,G,W,S) case M: downVector<U,1,G,S><<<dim3(260*G/W,b/G),32*W,0,s>>>(p,vec,low); break
        switch(mode) {
            GROUP(1,16,1,4,0);
            GROUP(2,16,2,4,0);
            GROUP(3,16,2,8,0);
            GROUP(4,16,2,2,0);
            GROUP(5,8,2,4,0);
            GROUP(6,32,2,4,0);
            GROUP(7,16,1,4,1);
            GROUP(8,16,1,4,5);
            GROUP(9,16,1,4,13);
            GROUP(10,16,1,2,1);
            GROUP(11,16,1,2,5);
            GROUP(12,16,1,2,13);
        }
#undef GROUP
#else
#define TRY(M, U, T, W)                                                                                        \
    case M:                                                                                                    \
        downVector<U, T><<<dim3(260 / W, b / T), 32 * W, 0, s>>>(p, vec, low);                                 \
        break
        switch (mode) {
            TRY(1, 4, 1, 2);
            TRY(2, 8, 1, 2);
            TRY(3, 16, 1, 2);
            TRY(4, 32, 1, 2);
            TRY(5, 64, 1, 2);
            TRY(6, 16, 1, 4);
            TRY(7, 32, 1, 4);
            TRY(8, 8, 2, 2);
            TRY(9, 16, 2, 2);
            TRY(10, 32, 2, 2);
            TRY(11, 16, 2, 4);
            TRY(12, 32, 1, 1);
        }
#undef TRY
#endif
    };
    constexpr int modes = 13;
    std::array<cudaGraphExec_t, modes> graphs;
    vector<float> gold, check(b * (8192 * 2 + 260));
    for (int m = 0; m < modes; m++) {
        cudaGraph_t g;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < planes; i++)
            run(m, i);
        CHECK(cudaStreamEndCapture(s, &g));
        CHECK(cudaGraphInstantiate(&graphs[m], g, 0));
        CHECK(cudaGraphDestroy(g));
        CHECK(cudaMemcpy(res, init.data(), b * 8192 * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemsetAsync(low, 0xff, b * 260 * 4, s));
        CHECK(cudaMemsetAsync(normed, 0xff, b * 8192 * 4, s));
        CHECK(cudaGraphLaunch(graphs[m], s));
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaMemcpy(check.data(), res, b * 8192 * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(check.data() + b * 8192, normed, b * 8192 * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(check.data() + b * 16384, low, b * 260 * 4, cudaMemcpyDeviceToHost));
        if (!m)
            gold = check;
        require(!memcmp(gold.data(), check.data(), check.size() * 4), "mismatch");
    }
    if (profile) {
        CHECK(cudaProfilerStart());
        run(0, 0);
        run(4, 1);
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaProfilerStop());
    }
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::array<vector<float>, modes> times;
    for (int k = 0; k < 10; k++)
        for (int j = 0; j < modes; j++) {
            int m = k % 2 ? modes - 1 - j : j;
            CHECK(cudaMemcpyAsync(res, init.data(), b * 8192 * 4, cudaMemcpyHostToDevice, s));
            CHECK(cudaEventRecord(start, s));
            for (int i = 0; i < 6; i++)
                CHECK(cudaGraphLaunch(graphs[m], s));
            CHECK(cudaEventRecord(stop, s));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            times[m].push_back(ms * 1000 / (planes * 6));
        }
    for (int m = 0; m < modes; m++) {
        std::sort(times[m].begin(), times[m].end());
        printf("width=%d mode=%d exact=%zu median_us=%.4f\n", b, m, check.size(),
               .5 * (times[m][4] + times[m][5]));
        CHECK(cudaGraphExecDestroy(graphs[m]));
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaStreamDestroy(s));
}
int main(int argc, char **argv) try {
    Weights w("C:/models/Qwen4-35B-A3B");
    if (argc == 2 && string(argv[1]) == "--profile")
        bench(w, 4, true);
    else
        for (int b : {
#ifdef HC_GROUPS
            4,6,8
#else
            2,4,8
#endif
        })
            bench(w, b, false);
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
