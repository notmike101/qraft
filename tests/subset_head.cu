// Compare seven gathered rows of logits to the full vocabulary, using real Q6_K weights.
#include "../src/engine.cuh"
#include <cuda_profiler_api.h>
#include <random>
#include <numeric>

int main(int argc, char **argv) try {
    constexpr int rows = 248320, batch = 7, bytes = rows * 1680;
    Weights model("C:/models/Qwen4-35B-A3B");
    const auto &t = model.a.tensors.at("output.weight");
    require(t.type == Q6K && t.bytes == bytes, "unexpected matrix shape");
    Arena a;
    a.alloc(880 * MiB);
    auto raw = a.get<Byte>(bytes), w = a.get<Byte>(bytes);
    auto x = a.get<float>(batch * 2048), y = a.get<float>(batch * rows);
    auto packed = a.get<float4>(batch * 512);
    auto ids = a.get<int>(rows);
    std::mt19937 rnd(26);
    vector<float> input(batch * 2048), reference(batch * rows);
    for (auto &v : input)
        v = (int(rnd() % 32768) - 16384) / 8192.f;
    CHECK(cudaMemcpy(raw, t.host, bytes, cudaMemcpyHostToDevice));
    packHead<<<rows, 256>>>(raw, w);
    CHECK(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
    // Independent scalar loads of the original activations for all seven positions.
    for (int j = 0; j < batch; j++)
        packedHead<1><<<rows / 4, 128>>>(w, x + j * 2048, y + j * rows);
    CHECK(cudaMemcpy(reference.data(), y, reference.size() * 4, cudaMemcpyDeviceToHost));
    packInputs<<<dim3(4, batch), 128>>>(x, packed, 2048, 2048);
    if (argc == 2 && string(argv[1]) == "--profile") {
        vector<int> mapping(65536);
        std::iota(mapping.begin(), mapping.end(), 0);
        CHECK(cudaMemcpy(ids, mapping.data(), mapping.size()*4, cudaMemcpyHostToDevice));
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStart());
        packedHead<1, batch, true, true><<<65536 / 4, 128>>>(w, (C)packed, y, ids);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return 0;
    }
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int n : {256, 32768, 49152, 65536, 81920, 98304, rows}) {
        vector<int> order(rows);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin() + 3 * n / 4, order.end(), rnd);
        order.resize(n);
        std::sort(order.begin(), order.end());
        CHECK(cudaMemcpy(ids, order.data(), n * 4, cudaMemcpyHostToDevice));
        for (int mode : {0,1,2,3}) {
            auto launch = [&] {
                if (mode == 0)
                    packedHead<1, batch, true, true><<<n / 4, 128>>>(w, (C)packed, y);
                if (mode == 1)
                    packedHead<1, batch, true, true><<<n / 4, 128>>>(w, (C)packed, y, ids);
                if (mode == 2)
                    packedHead<2, batch, true, true><<<n / 4, 128>>>(w, (C)packed, y, ids);
                if (mode == 3)
                    packedHead<1, batch, false, true><<<n / 4, 128>>>(w, x, y, ids);
            };
            CHECK(cudaMemset(y, 0xff, batch * n * 4));
            launch();
            vector<float> got(batch * n);
            CHECK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
            for (int j = 0; j < batch; j++)
                for (int i = 0; i < n; i++) {
                    auto ref = reference[j * rows + (mode ? order[i] : i)];
                    require(std::isfinite(ref) && !memcmp(&ref, &got[j * n + i], 4), "gather mismatch");
                }
            vector<float> times;
            for (int rep = 0; rep < 9; rep++) {
                CHECK(cudaEventRecord(start));
                for (int it = 0; it < 32; it++)
                    launch();
                CHECK(cudaEventRecord(stop));
                CHECK(cudaEventSynchronize(stop));
                float ms;
                CHECK(cudaEventElapsedTime(&ms, start, stop));
                times.push_back(ms * 1000 / 32);
            }
            std::sort(times.begin(), times.end());
            printf("rows=%d mode=%d exact=%zu median_us=%.4f weight_GBps=%.2f\n",
                   n, mode, got.size(), times[4], n * 1.68 / times[4]);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
