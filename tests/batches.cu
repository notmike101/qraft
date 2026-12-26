#include "../src/engine.cuh"
#include "../src/warp_expert.cuh"
#include <random>
#include <cuda_profiler_api.h>
#include <algorithm>

// Draw unique experts from the measured prompt frequencies, independently
// for each token. This checks padding and reuse, not full-engine throughput.
template <int Type>
void measure(Weights &model, int layer, const string &role, int rows, const int *counts, bool profile = false,
             bool split = false, bool warp = false, bool packed = false) {
    Arena mem;
    mem.alloc(300 * MiB);
    auto t = model.a.tensors.at("blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight");
    require(t.type == Type, "format");
    auto weights = mem.get<Byte>(t.bytes);
    CHECK(cudaMemcpy(weights, t.host, t.bytes, cudaMemcpyHostToDevice));
    F x = mem.get<float>(rows * 4096), y = mem.get<float>(rows * 8 * t.rows);
    auto groups = mem.get<Groups>(1);
    auto h = std::make_unique<Groups>();
    vector<float> in(rows * 4096), out(rows * 8 * t.rows), gold;
    std::mt19937 rng(22);
    std::discrete_distribution<int> choose(counts, counts + 256);
    for (int i = 0; i < rows; ++i) {
        bool used[256] = {};
        for (int k = 0; k < 8; ++k) {
            int e = choose(rng);
            while (used[e])
                e = choose(rng);
            used[e] = true;
            h->rows[e][h->count[e]++] = i * 8 + k;
        }
    }
    for (auto &v : in)
        v = (int(rng() % 20379) - 10189) / 3611.f;
    CHECK(cudaMemcpy(x, in.data(), 4 * in.size(), cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    auto bench = [&](int width, int outputs, auto fn) {
        h->used = 0;
        for (int e = 0; e < 256; e++)
            for (int j = 0; j < h->count[e]; j += width) {
                require(h->used < 768, "fixture exceeds tile capacity");
                h->list[h->used++] = {e, j, std::min(width, h->count[e] - j)};
            }
        CHECK(cudaMemcpy(groups, h.get(), sizeof(Groups), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(y, 0xff, out.size() * 4));
        fn();
        CHECK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
        if (gold.empty()) {
            for (float z : out)
                require(std::isfinite(z), "unwritten");
            gold = out;
        }
        require(!memcmp(gold.data(), out.data(), out.size() * 4), "matrix mismatch");
        vector<float> us;
        for (int it = 0; it < 5; it++) {
            CHECK(cudaEventRecord(start));
            for (int rep = 0; rep < 6; rep++)
                fn();
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            us.push_back(ms * 1000 / 6);
        }
        std::sort(us.begin(), us.end());
        printf("layer=%d role=%s batch=%d outputs=%d inputs=%d tiles=%d exact=%zu us=%.2f\n", layer,
               role.c_str(), rows, outputs, width, h->used, out.size(), us[2]);
        fflush(stdout);
    };
#define TILE(R, W)                                                                                             \
    bench(W, R, [&] {                                                                                          \
        matrixExpert<Type, R, Type != Q6K, W><<<dim3(t.rows / (4 * R), (rows * 8 + W - 1) / W + 256), 128>>>(  \
            groups, weights, x, y, t.cols, t.rows, int(rowBytes(Type, t.cols)), t.cols == 512);                \
    })
    if constexpr (Type == Q4K || Type == Q5K || Type == Q6K) {
        if constexpr (Type == Q4K || Type == Q5K) {
            if (packed) {
                auto dir = mem.get<Directory>(1);
                Directory host{};
                for (int i = 0; i < 256; i++)
                    host.slot[i] = i;
                CHECK(cudaMemcpy(dir, &host, sizeof(host), cudaMemcpyHostToDevice));
                int stride = int(t.bytes / 256);
                require(stride == 4096 * (Type == Q4K ? 144 : 176), "packed plane size");
                Bank plane{weights, weights, stride, stride, 256};
                int bytes = int(rowBytes(Type, t.cols));
                for (int pass = 0; pass < 4; pass++) {
                    int modes = Type == Q4K ? 2 : 3;
                    for (int k = 0; k < modes; k++) {
                        int mode = pass % 2 ? modes - 1 - k : k;
                        CHECK(cudaMemcpy(weights, t.host, t.bytes, cudaMemcpyHostToDevice));
                        if (mode == 1)
                            loadPackedBank<true, false><<<dim3(128, 256, 1), 128>>>(plane, dir, true);
                        if (mode == 2)
                            loadPackedBank<true, true><<<dim3(128, 256, 1), 128>>>(plane, dir, true);
                        CHECK(cudaDeviceSynchronize());
                        if (!pass && mode == (Type == Q4K ? 1 : 2)) {
                            vector<Byte> ref(t.bytes), cpu(t.bytes);
                            CHECK(cudaMemcpy(ref.data(), weights, t.bytes, cudaMemcpyDeviceToHost));
                            size_t block = Type == Q4K ? 144 : 176;
                            HostWorkers team(8);
                            team.run(t.bytes / block, [&](size_t lo, size_t hi) {
                                packHostBlocks<Type == Q5K>(cpu.data() + block * lo, t.host + block * lo,
                                                            hi - lo);
                            });
                            require(cpu == ref, "host packing differs from arbitrary raw GPU weights");
                            fprintf(stderr, "packed bytes checked=%zu layer=%d role=%s\n", t.bytes, layer,
                                    role.c_str());
                        }
                        printf("packed=%d pass=%d ", mode, pass);
                        bench(8, 8, [&] {
                            scheduleTails<<<1, 256>>>(groups);
                            if (mode == 0)
                                launchSplit<Type, true, 0>(nullptr, groups, weights, x, y, t.cols, t.rows,
                                                           bytes, t.cols == 512, rows);
                            if (mode == 1)
                                launchSplit<Type, true, 1>(nullptr, groups, weights, x, y, t.cols, t.rows,
                                                           bytes, t.cols == 512, rows);
                            if (mode == 2)
                                launchSplit<Type, true, 2>(nullptr, groups, weights, x, y, t.cols, t.rows,
                                                           bytes, t.cols == 512, rows);
                        });
                    }
                }
                CHECK(cudaEventDestroy(start));
                CHECK(cudaEventDestroy(stop));
                return;
            }
        }
        if (warp) {
            float4 *tmp = mem.get<float4>(rows * 1024);
            auto run = [&](int mode) {
                scheduleTails<<<1, 256>>>(groups);
                int bytes = int(rowBytes(Type, t.cols));
                if (mode == 0)
                    launchSplit<Type, true>(nullptr, groups, weights, x, y, t.cols, t.rows, bytes,
                                            t.cols == 512, rows);
                if constexpr (Type != Q6K) {
                    if (mode == 1)
                        launchWarpExpert<Type>(nullptr, groups, weights, x, y, t.cols, t.rows, bytes,
                                               t.cols == 512, rows);
                    if (mode == 2)
                        launchWarpExpert<Type, true>(nullptr, groups, weights, x, y, t.cols, t.rows, bytes,
                                                     t.cols == 512, rows, tmp);
                }
                if (mode >= 3) {
                    packInputs<<<dim3((t.cols + 511) / 512, t.cols == 512 ? 8 * rows : rows), 128>>>(
                        x, tmp, t.cols, t.cols);
                    matrixExpert<Type, 4, Type != Q6K, 8, true, 1, false, true>
                        <<<dim3(t.rows / 16, rows + 96), 128>>>(groups, weights, (C)tmp, y, t.cols, t.rows,
                                                                bytes, t.cols == 512);
                    if (mode == 4)
                        matrixExpert<Type, 8, Type != Q6K, 4, true, 1, true, true>
                            <<<dim3(t.rows / 32, 256), 128>>>(groups, weights, (C)tmp, y, t.cols, t.rows, bytes,
                                                              t.cols == 512);
                    else
                        matrixExpert<Type, 8, Type != Q6K, 4, true, 1, true><<<dim3(t.rows / 32, 256), 128>>>(
                            groups, weights, x, y, t.cols, t.rows, bytes, t.cols == 512);
                }
            };
            if (profile) {
                CHECK(cudaMemcpy(groups, h.get(), sizeof(Groups), cudaMemcpyHostToDevice));
                CHECK(cudaProfilerStart());
                for (int i = 0; i < 5; i++)
                    if (i == 0 || Type != Q6K || i >= 3)
                        run(i);
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaProfilerStop());
            } else {
                for (int arm : {0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 4, 3, 2, 1, 0}) {
                    if (Type == Q6K && (arm == 1 || arm == 2))
                        continue;
                    printf("arm=%d ", arm);
                    bench(8, 4, [&] { run(arm); });
                }
            }
            CHECK(cudaEventDestroy(start));
            CHECK(cudaEventDestroy(stop));
            return;
        }
    }
    if (profile) {
        require(Type == Q5K && t.cols == 512, "profile matrix");
        if (split) {
            CHECK(cudaMemcpy(groups, h.get(), sizeof(Groups), cudaMemcpyHostToDevice));
            scheduleTails<<<1, 256>>>(groups);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStart());
            launchSplit<Type, true>(nullptr, groups, weights, x, y, t.cols, t.rows, int(rowBytes(Type, t.cols)),
                                    true, rows);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
            CHECK(cudaEventDestroy(start));
            CHECK(cudaEventDestroy(stop));
            return;
        }
        // Profile the identical 256-row workload with only the reduction changed.
        h->used = 0;
        for (int e = 0; e < 256; e++)
            for (int j = 0; j < h->count[e]; j += 8)
                h->list[h->used++] = {e, j, std::min(8, h->count[e] - j)};
        CHECK(cudaMemcpy(groups, h.get(), sizeof(Groups), cudaMemcpyHostToDevice));
        CHECK(cudaProfilerStart());
        matrixExpert<Type, 4, true, 8, false><<<dim3(t.rows / 16, rows + 256), 128>>>(
            groups, weights, x, y, t.cols, t.rows, int(rowBytes(Type, t.cols)), true);
        matrixExpert<Type, 4, true, 8, true><<<dim3(t.rows / 16, rows + 256), 128>>>(
            groups, weights, x, y, t.cols, t.rows, int(rowBytes(Type, t.cols)), true);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
        return;
    }
    TILE(4, 8);
    auto scatter = [&] {
        bench(8, 4, [&] {
            matrixExpert<Type, 4, Type != Q6K, 8, true><<<dim3(t.rows / 16, rows + 256), 128>>>(
                groups, weights, x, y, t.cols, t.rows, int(rowBytes(Type, t.cols)), t.cols == 512);
        });
    };
    printf("scatter ");
    scatter();
    TILE(4, 8);
    printf("scatter ");
    scatter();
    for (int pass = 0; pass < 3; pass++) {
        printf("tails ");
        bench(8, 4, [&] {
            launchTails<Type>(nullptr, groups, weights, x, y, t.cols, t.rows, int(rowBytes(Type, t.cols)),
                              t.cols == 512, rows);
        });
        printf("split ");
        bench(8, 4, [&] {
            scheduleTails<<<1, 256>>>(groups);
            launchSplit<Type>(nullptr, groups, weights, x, y, t.cols, t.rows, int(rowBytes(Type, t.cols)),
                              t.cols == 512, rows);
        });
        printf("split8 ");
        bench(8, 8, [&] {
            scheduleTails<<<1, 256>>>(groups);
            launchSplit<Type, true>(nullptr, groups, weights, x, y, t.cols, t.rows, int(rowBytes(Type, t.cols)),
                                    t.cols == 512, rows);
        });
        printf("tiny ");
        bench(8, 4, [&] {
            launchTails<Type, true>(nullptr, groups, weights, x, y, t.cols, t.rows, int(rowBytes(Type, t.cols)),
                                    t.cols == 512, rows);
        });
        printf("scatter ");
        scatter();
    }
    TILE(2, 8);
    TILE(8, 8);
    TILE(4, 4);
    TILE(8, 4);
    TILE(4, 6);
    TILE(8, 6);
    TILE(2, 12);
    TILE(4, 12);
    TILE(2, 16);
    TILE(4, 16);
    TILE(4, 8);
#undef TILE
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}
int main(int argc, char **argv) try {
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free > 20ull * 1024 * MiB, "GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    int counts[40][256];
    std::ifstream f("results/prefix-150000.bin", std::ios::binary);
    f.seekg(-std::streamoff(sizeof(counts) + 8), std::ios::end);
    f.read((char *)counts, sizeof(counts));
    require(f.good(), "missing fixture");
    for (auto &h : counts) {
        int k = 0, sum = 0;
        for (int v : h) {
            require(v >= 0 && v <= 150000, "count");
            k += v > 0;
            sum += v;
        }
        require(k >= 8 && sum == 1200000, "frequency table");
    }
    if (argc == 2 && string(argv[1]) == "packed") {
        measure<Q4K>(model, 0, "gate", 256, counts[0], false, false, false, true);
        measure<Q5K>(model, 0, "down", 256, counts[0], false, false, false, true);
        measure<Q5K>(model, 25, "up", 256, counts[25], false, false, false, true);
        return 0;
    }
    if (argc == 2 && string(argv[1]) == "warp") {
        measure<Q4K>(model, 0, "gate", 256, counts[0], false, false, true);
        measure<Q5K>(model, 0, "down", 256, counts[0], false, false, true);
        measure<Q5K>(model, 25, "up", 256, counts[25], false, false, true);
        measure<Q6K>(model, 25, "down", 256, counts[25], false, false, true);
        return 0;
    }
    if (argc == 2 && string(argv[1]) == "warp-up-profile") {
        measure<Q5K>(model, 25, "up", 256, counts[25], true, false, true);
        return 0;
    }
    if (argc == 2 && string(argv[1]) == "warp-profile") {
        measure<Q5K>(model, 0, "down", 256, counts[0], true, false, true);
        return 0;
    }
    if (argc > 1) {
        measure<Q5K>(model, 0, "down", 256, counts[0], true, string(argv[1]) == "split");
        return 0;
    }
    measure<Q4K>(model, 0, "gate", 256, counts[0]);
    measure<Q5K>(model, 0, "down", 256, counts[0]);
    measure<Q5K>(model, 25, "up", 256, counts[25]);
    measure<Q6K>(model, 25, "down", 256, counts[25]);
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}