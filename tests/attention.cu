#include "../src/engine.cuh"
#include <random>
#include <numeric>
#include <cuda_profiler_api.h>
// Use the real 150K address space and changing, sorted, sparse block IDs.
// Include a partial last block. Inputs are fixed for each comparison.
void test(int batch, bool split = false, bool profile = false) {
    constexpr int n = 150512, chunks = 33;
    Arena mem;
    mem.alloc(512 * MiB);
    Cache cache{mem.get<half>(n * 1024), nullptr, nullptr};
    auto in = mem.get<Input>(batch);
    auto ids = mem.get<int>(batch * 512);
    auto query = mem.get<float>(batch * 8192);
    int size = batch * 16 * chunks * 258;
    auto out = mem.get<float>(size);
    vector<float> gold(size), values(size), q(batch * 8192);
    vector<Input> positions(batch);
    vector<int> rows(37500);
    std::iota(rows.begin(), rows.end(), 0);
    std::mt19937 rng(228);
    vector<int> selection(batch * 512);
    for (int t = 0; t < batch; t++) {
        positions[t].pos = 150000 + t;
        std::shuffle(rows.begin(), rows.end(), rng);
        std::sort(rows.begin(), rows.begin() + 512);
        std::copy_n(rows.begin(), 512, selection.begin() + 512 * t);
    }
    for (auto &v : q)
        v = (int(rng() % 8371) - 4185) / 4866.f;
    vector<half> kv(1024 * 1024);
    for (auto &v : kv)
        v = __float2half((int(rng() % 145733) - 72866) / 30242.f);
    for (int p = 0; p < n; p += 1024)
        CHECK(cudaMemcpy(cache.kv + p * 1024, kv.data(), std::min(1024, n - p) * 2048, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(in, positions.data(), sizeof(Input) * batch, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ids, selection.data(), 4 * selection.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(query, q.data(), 4 * q.size(), cudaMemcpyHostToDevice));
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool first = true;
    auto measure = [&](const char *label, auto op) {
        CHECK(cudaMemsetAsync(out, 0, size * 4, stream));
        op();
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(values.data(), out, size * 4, cudaMemcpyDeviceToHost));
        if (first)
            gold = values;
        first = false;
        require(!memcmp(gold.data(), values.data(), size * 4), "attention split mismatch");
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        int reps = batch <= 8 ? 80 : 3;
        for (int i = 0; i < reps; i++)
            op();
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        cudaEvent_t a, b;
        CHECK(cudaEventCreate(&a));
        CHECK(cudaEventCreate(&b));
        vector<float> times;
        CHECK(cudaGraphLaunch(exec, stream));
        for (int k = 0; k < 7; k++) {
            CHECK(cudaEventRecord(a, stream));
            CHECK(cudaGraphLaunch(exec, stream));
            CHECK(cudaEventRecord(b, stream));
            CHECK(cudaEventSynchronize(b));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, a, b));
            times.push_back(ms * 1000 / reps);
        }
        std::sort(times.begin(), times.end());
        printf("batch %d %s exact=%d median_us=%.3f\n", batch, label, size, times[3]);
        CHECK(cudaEventDestroy(a));
        CHECK(cudaEventDestroy(b));
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
    };
#define TRY(H, G, U)                                                                                           \
    measure("heads" #H " gather" #G " unroll" #U, [&] {                                                        \
        attendTile<H, G, U>                                                                                    \
            <<<dim3(chunks, 16 / H, batch), 256, 0, stream>>>(in, query, cache, ids, out, chunks);             \
    })
    TRY(4, false, 8);
    if (profile) {
        CHECK(cudaProfilerStart());
        attendTile<4><<<dim3(chunks, 4, batch), 256, 0, stream>>>(in, query, cache, ids, out, chunks);
        attendTile<4, false, 16, 1>
            <<<dim3(chunks, 4, batch), 256, 0, stream>>>(in, query, cache, ids, out, chunks);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaProfilerStop());
        CHECK(cudaStreamDestroy(stream));
        return;
    }
    if (split) {
        TRY(4, true, 32);
#define SPLIT(A, U)                                                                                            \
    measure("split" #A " unroll" #U, [&] {                                                                     \
        attendTile<4, false, U, A>                                                                             \
            <<<dim3(chunks, 4, batch), 256, 0, stream>>>(in, query, cache, ids, out, chunks);                  \
    })
        SPLIT(1, 2);
        SPLIT(1, 4);
        SPLIT(1, 8);
        SPLIT(1, 16);
        SPLIT(2, 2);
        SPLIT(2, 4);
        SPLIT(2, 8);
        SPLIT(2, 16);
        SPLIT(3, 2);
        SPLIT(3, 4);
        SPLIT(3, 8);
        SPLIT(3, 16);
#undef SPLIT
        TRY(4, false, 8);
        CHECK(cudaStreamDestroy(stream));
        return;
    }
    TRY(4, true, 8);
    TRY(4, true, 16);
    TRY(4, true, 32);
    TRY(4, true, 64);
    TRY(4, false, 16);
    TRY(4, false, 32);
    TRY(4, false, 64);
    TRY(8, true, 8);
    TRY(8, true, 16);
    TRY(8, false, 8);
    TRY(2, true, 16);
    TRY(2, false, 16);
    TRY(4, false, 8);
#undef TRY
    CHECK(cudaStreamDestroy(stream));
}
int main(int argc, char **argv) try {
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free > 20ull * 1024 * MiB, "GPU busy");
    if (argc == 2 && string(argv[1]) == "--split") {
        for (int b : {1, 2, 4, 8, 256})
            test(b, true);
        return 0;
    }
    if (argc == 2 && string(argv[1]) == "--profile") {
        test(4, true, true);
        return 0;
    }
    require(argc == 1, "unknown attention mode");
    test(1);
    test(256);
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}