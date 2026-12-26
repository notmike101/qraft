// Same 78 post-injection projections as an integrated verification round.
#include "../src/engine.cuh"
#include "branch_pairs.cuh"
#include <array>
#include <random>
#include <cuda_profiler_api.h>

constexpr int planes = 78, bytes = 260 * 8192 * 17 / 16, modes = 16;

void run(cudaStream_t s, int mode, int b, Byte *p, const float4 *x, F y) {
    if (!mode) {
        if (b >= 4) laneHC<5,8,13,2><<<dim3(65,b/2),256,0,s>>>(p,p,x,y);
        else laneHC<5,8,13><<<dim3(65,b),128,0,s>>>(p,p,x,y);
        return;
    }
#define PAIR(M,T,U,S,E,G,W) case M: \
    branchPairs<T,U,S,E,G><<<dim3(260*G/W,((b+T-1)/T)/G),W*32,0,s>>>(p,x,y,b); break
    switch (mode) {
        PAIR(1,2,1,13,0,1,4);
        PAIR(2,2,2,13,0,1,4);
        PAIR(3,2,4,13,0,1,4);
        PAIR(4,2,8,13,0,1,4);
        PAIR(5,2,2,13,1,1,4);
        PAIR(6,2,4,13,1,1,4);
        PAIR(7,2,8,13,1,1,4);
        PAIR(8,2,4,0,0,1,4);
        PAIR(9,2,4,13,0,1,2);
        PAIR(10,2,4,13,1,1,2);
        PAIR(11,2,8,13,1,1,2);
        PAIR(12,1,8,13,1,1,4);
        PAIR(13,1,4,13,1,1,4);
        PAIR(14,1,8,13,1,2,8);
        PAIR(15,1,8,13,0,2,4);
        default: throw std::runtime_error("unknown branch arm");
    }
#undef PAIR
}

int main(int argc, char **argv) try {
    bool profile = argc == 3;
    int arm = profile ? std::stoi(argv[1]) : 0;
    int width = profile ? std::stoi(argv[2]) : 0;
    require(argc == 1 || profile, "pass arm and width for profiling");
    require(arm >= 0 && arm < modes && (arm < 14 || width % 2 == 0), "bad arm");
    require(!profile || width == 2 || width == 3 || width == 4 || width == 6 || width == 8, "width");
    Weights model("C:/models/Qwen4-35B-A3B");
    Arena a;
    a.alloc(205 * MiB);
    auto weights = a.get<Byte>(planes * bytes), raw = a.get<Byte>(bytes);
    auto x = a.get<float4>(planes * 8 * 2048);
    F y = a.get<float>(planes * 8 * 260);
    for (int i = 0; i < planes; ++i) {
        int layer = i < 2 ? i : 1 + i / 2;
        string suffix = i < 2 || i % 2 ? ".hc_ffn_" : ".hc_attn_";
        auto &q = model.a.tensors.at("blk." + std::to_string(layer) + suffix + "down_inject.weight");
        require(q.type == Q8 && q.bytes == bytes, "matrix shape");
        CHECK(cudaMemcpy(raw, q.host, bytes, cudaMemcpyHostToDevice));
        packQ8<<<260 * 8, 256>>>(raw, weights + i * bytes, 260 * 64);
        laneInPlace<<<260 * 8,64>>>(weights + i * bytes);
    }
    std::mt19937 rng(5542);
    vector<float> input(planes * 8 * 8192);
    for (auto &v : input) v = float(int(rng() % 65537) - 32768) / 12287;
    CHECK(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    if (profile) {
        CHECK(cudaProfilerStart());
        run(s, arm, width, weights, x, y);
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaProfilerStop());
        return 0;
    }
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int b : {2,3,4,6,8}) {
        int count = b == 3 ? 14 : modes;
        std::array<cudaGraphExec_t, modes> graphs;
        vector<float> gold, check(planes * b * 260);
        for (int m = 0; m < count; ++m) {
            cudaGraph_t g;
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < planes; ++i)
                run(s, m, b, weights + i * bytes, x + i * b * 2048, y + i * b * 260);
            CHECK(cudaStreamEndCapture(s, &g));
            CHECK(cudaGraphInstantiate(&graphs[m], g, 0));
            CHECK(cudaGraphDestroy(g));
            CHECK(cudaMemsetAsync(y, 0xff, check.size() * 4, s));
            CHECK(cudaGraphLaunch(graphs[m], s));
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(check.data(), y, check.size() * 4, cudaMemcpyDeviceToHost));
            for (auto v : check) require(std::isfinite(v), "nonfinite branch output");
            if (!m) gold = check;
            require(!memcmp(gold.data(), check.data(), check.size() * 4), "branch mismatch");
        }
        for (int pass = 0; pass < 12; ++pass) {
            for (int j = 0; j < count; ++j) {
                int m = pass % 2 ? count - 1 - j : j;
                CHECK(cudaEventRecord(start, s));
                for (int k = 0; k < 4; ++k) CHECK(cudaGraphLaunch(graphs[m], s));
                CHECK(cudaEventRecord(stop, s));
                CHECK(cudaEventSynchronize(stop));
                float ms;
                CHECK(cudaEventElapsedTime(&ms, start, stop));
                printf("%d,%d,%d,%zu,%.6f\n", b, m, pass, check.size(), ms * 1000 / (planes * 4));
            }
        }
        for (int m = 0; m < count; ++m) CHECK(cudaGraphExecDestroy(graphs[m]));
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaStreamDestroy(s));
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
