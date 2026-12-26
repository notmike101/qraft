// Compare the full post-injection normalization and projection at verification widths.
// The output for blockMix remains available in its original order.
#include "../src/engine.cuh"
#include "../src/vector_q8.cuh"
#ifdef Q4_INJECT_TILE
#include "../src/inject_tile.cuh"
#endif
#include <random>
#include <array>
#include <cuda_profiler_api.h>

void bench(Weights &model, int b, bool profile) {
    Arena a;
    a.alloc(190 * MiB);
    constexpr int planes = 32, bytes = 260 * 8192 * 17 / 16;
    auto w = a.get<Byte>(planes * bytes), raw = a.get<Byte>(bytes);
    auto vectors=a.get<Byte>(planes*bytes);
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
        CHECK(cudaMemcpy(vectors+i*bytes,w+i*bytes,bytes,cudaMemcpyDeviceToDevice));
        laneInPlace<<<260*8,64>>>(vectors+i*bytes);
    }
    CHECK(cudaDeviceSynchronize());
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    auto run = [&](int mode, int i) {
#ifdef Q4_INJECT_TILE
#define ARM(M,S,E,V) case M: injectTile<S,E,V><<<dim3(4,b),256,0,s>>>(res,value,prev,gamma,normed,vec); break
        switch (mode) {
            case 0: injectPack<<<dim3(4,b),256,0,s>>>(res,value,prev,gamma,normed,vec); break;
            ARM(1,0,0,0); ARM(2,1,0,0); ARM(3,0,1,0); ARM(4,1,1,0);
            ARM(5,0,0,1); ARM(6,1,0,1); ARM(7,0,1,1); ARM(8,1,1,1);
        }
#undef ARM
        auto p = vectors + i * bytes;
        if (b >= 4)
            laneHC<5,8,13,2><<<dim3(65,b/2),256,0,s>>>(p,p,vec,low);
        else
            laneHC<5,8,13><<<dim3(65,b),128,0,s>>>(p,p,vec,low);
#else
        auto p = w + i * bytes;
        if (!mode) {
            blockInjectNorm<<<dim3(4, b), 256, 0, s>>>(res, value, prev, gamma, normed);
            wideDown<260><<<dim3(130, b), 64, 0, s>>>(p, normed, low);
            return;
        }
        injectPack<<<dim3(4, b), 256, 0, s>>>(res, value, prev, gamma, normed, vec);
        if (mode==1) {
            if (b==8) downVector<16,1,2><<<dim3(65,4),256,0,s>>>(p,vec,low);
            else if (b==6) downVector<16,1,1,13><<<dim3(65,6),128,0,s>>>(p,vec,low);
            else downVector<16,1><<<dim3(65,b),128,0,s>>>(p,vec,low);
            return;
        }
#define ARM(M,V,U,W,S,G) case M: laneHC<V,U,S,G><<<dim3(260*G/W,b/G),32*W,0,s>>>(vectors+i*bytes,vectors+i*bytes,vec,low); break
        switch(mode) {
            ARM(2,5,8,4,0,1); ARM(3,5,8,4,13,1); ARM(4,5,8,2,0,1); ARM(5,5,16,4,0,1);
            ARM(6,5,8,4,0,2); ARM(7,5,8,8,0,2); ARM(8,5,4,4,0,2); ARM(9,5,4,8,0,2);
            ARM(10,5,4,8,13,2); ARM(11,5,4,4,13,2); ARM(12,5,8,8,13,2); ARM(13,5,8,4,13,2);
            ARM(14,1,4,8,0,2); ARM(15,1,8,8,0,2); ARM(16,1,8,4,0,2); ARM(17,1,4,4,0,2);
            ARM(18,3,4,8,0,2); ARM(19,3,8,8,0,2); ARM(20,3,8,4,0,2); ARM(21,3,4,4,0,2);
        }
#undef ARM
#endif
    };
#ifdef Q4_INJECT_TILE
    constexpr int modes = 9;
#else
    constexpr int modes = 22;
#endif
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
#ifdef Q4_INJECT_TILE
        CHECK(cudaMemsetAsync(vec, 0xff, b * 8192 * 4, s));
#endif
        CHECK(cudaGraphLaunch(graphs[m], s));
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaMemcpy(check.data(), res, b * 8192 * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(check.data() + b * 8192, normed, b * 8192 * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(check.data() + b * 16384, low, b * 260 * 4, cudaMemcpyDeviceToHost));
#ifdef Q4_INJECT_TILE
        vector<float> lanes(b * 8192);
        CHECK(cudaMemcpy(lanes.data(), vec, lanes.size() * 4, cudaMemcpyDeviceToHost));
        for (int j = 0; j < b * 8192; ++j) {
            int index = (j & ~127) + (j & 31) * 4 + ((j & 127) >> 5);
            require(!memcmp(&lanes[index], &check[b * 8192 + j], 4), "packed HC mismatch");
        }
        for (float v : check) require(std::isfinite(v), "nonfinite HC");
#endif
        if (!m)
            gold = check;
        require(!memcmp(gold.data(), check.data(), check.size() * 4), "mismatch");
    }
    if (profile) {
        CHECK(cudaProfilerStart());
        run(0, 0);
#ifdef Q4_INJECT_TILE
        run(8, 0);
#else
        run(1, 1);
        run(2, 2);
        run(7, 3);
#endif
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
#ifdef Q4_INJECT_TILE
        for (int b : {2,3,4,6,8})
#else
        for (int b : {2,4,6,8})
#endif
            bench(w, b, false);
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}


