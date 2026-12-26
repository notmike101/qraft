#include "../src/engine.cuh"
#include <array>
#include <random>
#include <cuda_profiler_api.h>
template <int Type> void test(Tensor t, const string &key, int b, bool profile) {
    Arena arena;
    int m = t.rows, n = t.cols;
    arena.alloc(t.bytes + (size_t(m + n) * b * 4) + MiB);
    auto w = arena.get<Byte>(t.bytes);
    t.gpu = w;
    F x = arena.get<float>(size_t(b) * n), y = arena.get<float>(size_t(b) * m);
    vector<float> input(b * n), check(b * m), gold(b * m);
    std::mt19937 rng(4809);
    for (auto &v : input)
        v = (int(rng() % 97541) - 48771) / 19079.f;
    CHECK(cudaMemcpy(w, t.host, t.bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
    auto run = [&](int mode) {
        switch (mode) {
        case 0:
            linear(nullptr, t, x, y, b);
            break;
#define TRY(K, R, T, U, S)                                                                                     \
    case K:                                                                                                    \
        launchFloat<Type, R, T, U, S>(nullptr, w, x, y, n, m, n, b);                                           \
        break
            TRY(1, 8, 8, 2, 4);
            TRY(2, 8, 8, 2, 1);
            TRY(3, 4, 8, 2, 4);
            TRY(4, 8, 4, 2, 4);
            TRY(5, 8, 8, 1, 4);
            TRY(6, 8, 8, 4, 4);
            TRY(7, 4, 8, 4, 4);
#undef TRY
        }
    };
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    constexpr int nModes = 8;
    std::array<vector<float>, nModes> times;
    for (int pass = 0; pass < 6; pass++) {
        for (int k = 0; k < nModes; k++) {
            int mode = pass % 2 ? nModes - 1 - k : k;
            if (!pass) {
                CHECK(cudaMemset(y, 0xff, check.size() * 4));
                run(mode);
                CHECK(cudaMemcpy(check.data(), y, check.size() * 4, cudaMemcpyDeviceToHost));
                if (!mode) {
                    for (auto f : check)
                        require(std::isfinite(f), "nonfinite reference");
                    gold = check;
                } else
                    require(!memcmp(check.data(), gold.data(), check.size() * 4), "batched matrix mismatch");
            }
            CHECK(cudaEventRecord(start));
            for (int i = 0; i < 5; i++)
                run(mode);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, end));
            times[mode].push_back(200 * ms);
        }
    }
    if (profile && b == 256) {
        CHECK(cudaProfilerStart());
        run(0);
        run(6);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
    }
    printf("%s,%d,%d,%d,%d,%zu", key.c_str(), Type, b, n, m, check.size());
    for (auto &v : times) {
        std::sort(v.begin(), v.end());
        printf(",%.3f", .5 * (v[2] + v[3]));
    }
    puts("");
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}

int main(int argc, char **argv) try {
    bool profile = argc == 2 && string(argv[1]) == "--profile";
    Weights w("C:/models/Qwen4-35B-A3B");
    puts("key,type,batch,n,m,exact,gemv_us,stripe_us,column_us,rows4_us,tokens4_us,loop1_us,loop4_us,"
         "rows4loop4_us");
    for (const string &name : {"blk.1.ple_key.weight", "blk.1.ple_value.weight", "blk.3.indexer.q_proj.weight",
                               "blk.3.indexer.k_proj.weight", "blk.0.ffn_gate_inp.weight"}) {
        auto t = w.a.tensors.at(name);
        require(t.type == BF || t.type == F32, "unexpected format");
        for (int b : {240, 256}) {
            if (t.type == F32)
                test<F32>(t, name, b, profile);
            else
                test<BF>(t, name, b, profile);
        }
        if (profile)
            break;
    }
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}