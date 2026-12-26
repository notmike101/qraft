#include "../src/engine.cuh"
#include "../src/panel.cuh"
#include <cuda_profiler_api.h>
#include <random>
#include <array>

template <int N, int T> void measure(Weights &model, string key, bool profile = false) {
    auto t = model.a.tensors.at((key == "attn_q" || key == "attn_k" ? "blk.3." : "blk.0.") + key + ".weight");
    int m = t.rows, pitch = N == 256 ? 260 : N;
    require(t.cols == N && t.type == Q8 && (m % 4) == 0, "matrix shape");
    Arena a;
    a.alloc(180 * MiB);
    auto raw = a.get<Byte>(t.bytes);
    t.gpu = raw;
    CHECK(cudaMemcpy(raw, t.host, t.bytes, cudaMemcpyHostToDevice));
    Byte *packed[4];
    for (auto &p : packed) {
        p = a.get<Byte>(t.bytes);
        packQ8<<<(N * m / 128 + 7) / 8, 256>>>(raw, p, N * m / 128);
    }
    F x = a.get<float>(pitch * T), y = a.get<float>(m * T);
    float4 *vec = a.get<float4>(N * T / 4);
    std::mt19937 rng(6512);
    vector<float> input(pitch * T), gold(m * T), out(m * T);
    for (float &v : input)
        v = float(int(rng() % 41673) - 20379) / 13777.f;
    CHECK(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
    prefill.packed = false;
    prefill.reuse = false;
    linear(nullptr, t, x, y, T, nullptr, false, pitch);
    CHECK(cudaMemcpy(gold.data(), y, m * T * 4, cudaMemcpyDeviceToHost));
    for (float v : gold)
        require(std::isfinite(v), "invalid reference");
    prefill.packed = true;
    prefill.verifyScratch = vec;
    auto run = [&](int mode, int i) {
        auto p = packed[i % 4];
        switch (mode) {
        case 0:
            t.gpu = p;
            linear(nullptr, t, x, y, T, nullptr, false, pitch);
            break;
        case 1:
            launchPanel<N, T, 1, 1, 64>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 2:
            launchPanel<N, T, 1, 4, 256>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 3:
            launchPanel<N, T, 1, 8, 128>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 4:
            launchPanel<N, T, 2, 1, 64>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 5:
            launchPanel<N, T, 2, 2, 128>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 6:
            launchPanel<N, T, 2, 4, 128>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 7:
            launchPanel<N, T, 4, 1, 64>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 8:
            launchPanel<N, T, 4, 2, 128>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 9:
            launchPanel<N, T, 4, 4, 128>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 11:
            launchPanel<N, T, 1, 4, 128>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 12:
            launchPanel<N, T, 1, 2, 128>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 13:
            launchPanel<N, T, 1, 2, 64>(nullptr, p, x, y, m, pitch, vec);
            break;
        case 10:
            launchPanel<N, T, 4, 2, 256>(nullptr, p, x, y, m, pitch, vec);
            break;
        }
    };
    if (profile) {
        run(0, 0);
        run(5, 1);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStart());
        run(0, 2);
        run(5, 3);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    constexpr int count = T == 3 || T == 6 ? 14 : 11;
    std::array<vector<float>, count> times;
    for (int pass = 0; pass < 8; pass++)
        for (int j = 0; j < count; j++) {
            int mode = pass % 2 ? count - 1 - j : j;
            CHECK(cudaMemset(y, 0xff, m * T * 4));
            run(mode, 0);
            CHECK(cudaMemcpy(out.data(), y, m * T * 4, cudaMemcpyDeviceToHost));
            require(!memcmp(gold.data(), out.data(), 4 * m * T), "target mismatch");
            CHECK(cudaEventRecord(start));
            for (int i = 0; i < 32; i++)
                run(mode, i);
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            times[mode].push_back(ms * 1000 / 32);
        }
    printf("%s,%d,%d", key.c_str(), T, m * T);
    for (auto &v : times) {
        std::sort(v.begin(), v.end());
        printf(",%.3f", (v[3] + v[4]) * .5f);
    }
    printf("\n");
    fflush(stdout);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}
template <int T> void sweep(Weights &model) {
    measure<2048, T>(model, "attn_qkv_gate");
    measure<4096, T>(model, "ssm_out");
    measure<2048, T>(model, "attn_q");
    measure<2048, T>(model, "attn_k");
}
int main(int argc, char **argv) try {
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free > 20000ull * MiB, "busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    if (argc == 2 && string(argv[1]) == "--mid-widths") {
        puts("matrix,width,exact,base,1x1x64,1x4x256,1x8x128,2x1x64,2x2x128,"
             "2x4x128,4x1x64,4x2x128,4x4x128,4x2x256,1x4x128,1x2x128,1x2x64");
        sweep<3>(model);
        sweep<6>(model);
        return 0;
    }
    if (argc > 1) {
        measure<2048, 4>(model, "attn_qkv_gate", true);
        return 0;
    }
    puts(
        "matrix,width,exact,base,1x1x64,1x4x256,1x8x128,2x1x64,2x2x128,2x4x128,4x1x64,4x2x128,4x4x128,4x2x256");
    sweep<2>(model);
    sweep<4>(model);

    sweep<8>(model);
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
