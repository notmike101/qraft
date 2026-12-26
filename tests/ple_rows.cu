#include "../src/engine.cuh"
#include <random>

template <int Width, int Rows, int Unroll>
static void launch(cudaStream_t s, B w, C x, F y, int m) {
    pleRows<Width, Rows, Unroll><<<m / (4 * Rows), 128, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16 *>(w), x, y, m);
}

template <int Width>
static void screen(Tensor t, int order) {
    constexpr int count = 32, modes = 7, passes = 10;
    int m = t.rows, n = t.cols;
    require((m == 2048 || m == 8192) && n == 2048 && t.type == BF, "expected BF16 PLE");
    Arena arena;
    arena.alloc(4 * t.bytes + size_t(m + n) * Width * 4 + MiB);
    auto w = arena.get<Byte>(4 * t.bytes);
    F x = arena.get<float>(Width * n), y = arena.get<float>(Width * m);
    vector<float> input(Width * n), gold(Width * m), check(Width * m);
    std::mt19937 rng(2547 + order);
    for (auto &v : input)
        v = (int(rng() % 97541) - 48771) / 19079.f;
    for (int i = 0; i < 4; ++i)
        CHECK(cudaMemcpy(w + i * t.bytes, t.host, t.bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    auto run = [&](int mode, int i) {
        t.gpu = w + (i % 4) * t.bytes;
        switch (mode) {
        case 0: return linear(s, t, x, y, Width);
        case 1: return launch<Width, 1, 2>(s, t.gpu, x, y, m);
        case 2: return launch<Width, 1, 4>(s, t.gpu, x, y, m);
        case 3: return launch<Width, 2, 2>(s, t.gpu, x, y, m);
        case 4: return launch<Width, 2, 4>(s, t.gpu, x, y, m);
        case 5: return launch<Width, 4, 2>(s, t.gpu, x, y, m);
        case 6: return launch<Width, 4, 4>(s, t.gpu, x, y, m);
        }
    };
    cudaGraphExec_t exec[modes];
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    vector<float> times[modes];
    for (int k = 0; k < modes; ++k) {
        CHECK(cudaMemsetAsync(y, 0xff, gold.size() * 4, s));
        run(k, 0);
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaMemcpy(check.data(), y, gold.size() * 4, cudaMemcpyDeviceToHost));
        if (!k) {
            for (auto v : check)
                require(std::isfinite(v), "nonfinite reference");
            gold = check;
        } else {
            require(!memcmp(check.data(), gold.data(), gold.size() * 4), "PLE output mismatch");
        }
        cudaGraph_t graph;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < count; ++i)
            run(k, i);
        CHECK(cudaStreamEndCapture(s, &graph));
        CHECK(cudaGraphInstantiate(&exec[k], graph, 0));
        CHECK(cudaGraphDestroy(graph));
        CHECK(cudaGraphLaunch(exec[k], s));
    }
    for (int pass = 0; pass < passes; ++pass) {
        for (int j = 0; j < modes; ++j) {
            int k = (pass + order) % 2 ? modes - 1 - j : j;
            CHECK(cudaEventRecord(start, s));
            CHECK(cudaGraphLaunch(exec[k], s));
            CHECK(cudaEventRecord(end, s));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, end));
            times[k].push_back(1000 * ms / count);
        }
    }
    for (int k = 0; k < modes; ++k) {
        CHECK(cudaGraphExecDestroy(exec[k]));
        auto &v = times[k];
        std::sort(v.begin(), v.end());
        printf("%d,%d,%d,%d,%zu,%.4f\n", order, m, Width, k, gold.size(), (v[4] + v[5]) * .5);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaStreamDestroy(s));
}

int main() try {
    Weights w("C:/models/Qwen4-35B-A3B");
    puts("order,rows,width,mode,exact,median_us");
    for (int order = 0; order < 2; ++order) {
        for (const string &name : {"blk.1.ple_key.weight", "blk.1.ple_value.weight"}) {
            auto t = w.a.tensors.at(name);
            screen<1>(t, order);
            screen<2>(t, order);
            screen<3>(t, order);
            screen<4>(t, order);
            screen<6>(t, order);
            screen<8>(t, order);
        }
    }
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
