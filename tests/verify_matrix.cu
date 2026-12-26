#include "../src/engine.cuh"
#include "../src/verify_matrix.cuh"
#include <cuda_profiler_api.h>
#include <random>
#include <array>

template <int N, int T> void measure(Weights &model, string key, bool profile = false) {
    auto t = model.a.tensors.at("blk.0." + key + ".weight");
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
    prefill.reuse = false;
    linear(nullptr, t, x, y, T, nullptr, false, pitch);
    CHECK(cudaMemcpy(gold.data(), y, m * T * 4, cudaMemcpyDeviceToHost));
    for (float v : gold)
        require(std::isfinite(v), "invalid reference");
    auto run = [&](int mode, int i) {
        auto p = packed[i % 4];
        switch (mode) {
        case 0:
            launchPacked<1, 1>(nullptr, p, x, y, N, m, pitch, T);
            break;
        case 1:
            launchPacked<4, 8, true>(nullptr, p, x, y, N, m, pitch, T);
            break;
        case 2:
            launchPacked<1, T>(nullptr, p, x, y, N, m, pitch, T);
            break;
        case 3:
            launchPacked<2, T>(nullptr, p, x, y, N, m, pitch, T);
            break;
        default:
            packInputs<<<dim3((N + 511) / 512, T), 128>>>(x, vec, N, pitch);
            if (mode == 4)
                verifyMatrix<N, T><<<(m + 3) / 4, 128>>>(p, vec, y, m);
            else
                verifyMatrix<N, T, 2><<<(m + 1) / 2, 64>>>(p, vec, y, m);
        }
    };
    if (profile) {
        run(1, 0);
        run(4, 1);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStart());
        run(1, 2);
        run(4, 3);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::array<vector<float>, 6> times;
    for (int pass = 0; pass < 8; pass++)
        for (int j = 0; j < 6; j++) {
            int mode = pass % 2 ? 5 - j : j;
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
    measure<8192, T>(model, "hc_ffn_down_inject");
    measure<256, T>(model, "hc_attn_up");
}
int main(int argc, char **) try {
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free > 20000ull * MiB, "busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    if (argc > 1) {
        measure<2048, 4>(model, "attn_qkv_gate", true);
        return 0;
    }
    puts("matrix,width,exact,independent_us,scatter48_us,warp1_us,warp2_us,vector4_us,vector2_us");
    sweep<2>(model);
    sweep<4>(model);
    sweep<6>(model);
    sweep<8>(model);
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
