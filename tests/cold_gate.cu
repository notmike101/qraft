// Synthetic router scores exercise known miss counts and repeated groups.
// Compare the full output buffer (including the shared expert and padding)
// and the three planes in every new physical slot. No model files required.
#include "../src/qsa.cuh"
#include "../src/kvfifo.cuh"
#include "../src/grouped.cuh"
#include "../src/decode.cuh"
#include "../src/cold_gate.cuh"
#include "../src/cold_down.cuh"
#include <cuda_profiler_api.h>
#include <random>

template <class T> T *allocDevice(size_t n) {
    T *p;
    CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

template <int Type, bool Project = false> void exercise(int profile) {
    constexpr int slots = 160, gate = Type == Q4K ? 589824 : 720896;
    constexpr int down = Type == Q4K ? 720896 : 860160;
    constexpr int bytes = 2 * gate + down;
    constexpr int capacity = 8 * 9216;
    Byte *host;
    CHECK(cudaHostAlloc(&host, size_t(bytes) * 256, cudaHostAllocMapped));
    std::mt19937 rng(44);
    // Fill both planes with finite scales, varied packed codes and minima.
    // The optional Q6 projection test also sets finite signed block scales.
    std::uniform_int_distribution<int> dist(1, 119);
    for (size_t i = 0; i < size_t(bytes) * 256; i += 4)
        *reinterpret_cast<unsigned *>(host + i) = rng();
    for (int i = 0; i < 512 * gate; i += gate / 4096) {
        auto p = reinterpret_cast<unsigned short *>(host + i);
        p[0] = 0x0800 + dist(rng);
        p[1] = 0x1000 + dist(rng);
    }
    if constexpr (Project) {
        static_assert(Type == Q5K && down == 860160);
        for (size_t tile = size_t(512) * gate; tile < size_t(bytes) * 256; tile += 6720) {
            auto scales = reinterpret_cast<unsigned short *>(host + tile + 208 * 32);
            for (int j = 0; j < 32; ++j)
                scales[j] = 0x0800 + dist(rng);
        }
    }
    Byte *mapped;
    CHECK(cudaHostGetDevicePointer(&mapped, host, 0));
    Bank bank{mapped, allocDevice<Byte>(size_t(bytes) * slots), gate, down, slots};
    auto dir = allocDevice<Directory>(2);
    int *ids = allocDevice<int>(64), *peer = allocDevice<int>(192);
    auto coeff = allocDevice<float>(64), x = allocDevice<float>(8 * 2048);
    auto scores = allocDevice<float>(8 * 256), out = allocDevice<float>(capacity);
    // Every shared Q8 scale is 0x1414 and all values are nonzero.
    auto shared = allocDevice<Byte>(2 * 1024 * 1024);
    CHECK(cudaMemset(shared, 20, 2 * 1024 * 1024));
    vector<float> input(8 * 2048), logits(8 * 256), control(capacity), actual(capacity);
    for (float &v : input)
        v = (int(rng() % 1009) - 504) / 255.f;
    CHECK(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
    constexpr int projection = Project ? 8 * 9 * 2048 + 64 : 0;
    vector<float> result(projection), reference(projection);
    auto dest = Project ? allocDevice<float>(projection) : nullptr;
    cudaStream_t stream, side;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    cudaEvent_t fork, join, start, stop;
    CHECK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
    CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    vector<Byte> plane(down);
    for (int width : {2, 3, 4, 6, 8})
        for (int misses : {0, 1, 2, 4, 8, 64}) {
            if (profile >= 0 && (width != 8 || misses != 1))
                continue;
            if (misses == 64 && width != 8)
                continue;
            Directory initial{};
            initial.loaded = initial.limit = slots;
            initial.keep = 96;
            for (int j = 0; j < 256; ++j) {
                initial.slot[j] = (j < slots ? j : -1);
                initial.heat[j] = float(j) / 256.f;
            }
            // First four experts repeat on every position. The first missing
            // expert spans both groups at width 6 and 8. The stress case uses
            // 64 different cold experts. Use a descending score per slot.
            std::fill(logits.begin(), logits.end(), -25.f);
            for (int t = 0; t < width; ++t)
                for (int j = 0; j < 8; ++j) {
                    int logical = j < 4 ? j : 4 * t + j;
                    int id = misses == 64 ? 160 + 8 * t + j : logical < misses ? 160 + logical : logical;
                    logits[t * 256 + id] = float(9 - j);
                }
            CHECK(cudaMemcpy(dir + 1, &initial, sizeof(Directory), cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(scores, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice));
            cudaGraphExec_t exec[3] = {};
            for (int mode = 0; mode < 3; ++mode) {
                if (profile > 0 && mode != profile && mode != 0)
                    continue;
                // Poison the unprotected slots so an omitted copy cannot pass
                // because the preceding schedule happened to fill that slot.
                CHECK(cudaMemset(bank.base, 0xff, size_t(bytes) * slots));
                for (int k = 0; k < 2; ++k)
                    CHECK(cudaMemcpy(bank.base + bank.offset(k, slots), host + bank.offset(k, 256), 96 * gate,
                                     cudaMemcpyHostToDevice));
                if constexpr (Project) {
                    CHECK(cudaMemcpy(bank.base + bank.offset(2, slots), host + bank.offset(2, 256), 96 * down,
                                     cudaMemcpyHostToDevice));
                    CHECK(cudaMemset(dest, 0xff, 4 * projection));
                }
                CHECK(cudaMemset(out, 0xff, 4 * capacity));
                cudaGraph_t graph;
                CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                CHECK(cudaMemcpyAsync(dir, dir + 1, sizeof(Directory), cudaMemcpyDeviceToDevice, stream));
                if (width == 2) {
                    if (mode)
                        lookupBank<true, false, true, true, false, true>
                            <<<1, 256, 0, stream>>>(dir, ids, .999f, 8 * width, peer, scores, coeff);
                    else
                        lookupBank<true, false, true, true>
                            <<<1, 256, 0, stream>>>(dir, ids, .999f, 8 * width, peer, scores, coeff);
                } else {
                    if (mode)
                        lookupBank<true, true, true, true, false, true>
                            <<<1, 256, 0, stream>>>(dir, ids, .999f, 8 * width, peer, scores, coeff);
                    else
                        lookupBank<true, true, true, true>
                            <<<1, 256, 0, stream>>>(dir, ids, .999f, 8 * width, peer, scores, coeff);
                }
                if (!mode)
                    copyPlanes<0><<<dim3(8, 1, 2), 128, 0, stream>>>(bank, dir);
                CHECK(cudaEventRecord(fork, stream));
                CHECK(cudaStreamWaitEvent(side, fork));
                if (mode)
                    launchColdGate(Project ? 2 : mode, side, bank, dir, x, out, peer);
                else
                    copyPlanes<2><<<16, 128, 0, side>>>(bank, dir);
                const bool concurrent = Project && mode == 2;
                if (concurrent)
                    launchColdDown(side, bank, dir, out, dest, peer);
                CHECK(cudaEventRecord(join, side));
                const auto peers = peer + (mode ? 64 : 0);
                constexpr int unroll = Type == Q4K ? 4 : 2, finish = Type == Q4K ? 2 : 0;
                dim3 grid(128, 9 * width);
                if (width >= 4)
                    tiledGate<Type, 128, 8, unroll, 17, 2, 2, 8, finish>
                        <<<dim3(128, 8 * width + (width + 1) / 2), 128, 0, stream>>>(
                            bank, shared, shared, x, out, ids, peers, 8 * width);
                else if (width == 3)
                    tiledGate<Type, 128, 8, unroll, 5, 1, 0, 4, finish, 1>
                        <<<grid, 128, 0, stream>>>(bank, shared, shared, x, out, ids, peers, 8 * width);
                else
                    tiledGate<Type, 128, 8, unroll, 5, 1, 0, 4, finish>
                        <<<grid, 128, 0, stream>>>(bank, shared, shared, x, out, ids, peers, 8 * width);
                if (!concurrent)
                    CHECK(cudaStreamWaitEvent(stream, join));
                if constexpr (Project) {
                    launchPanelDown(stream, bank, shared, out, dest, dest + width * 8 * 2048, ids,
                                    peer + (concurrent ? 64 : 0), width);
                    if (concurrent)
                        CHECK(cudaStreamWaitEvent(stream, join));
                }
                CHECK(cudaStreamEndCapture(stream, &graph));
                CHECK(cudaGraphInstantiate(&exec[mode], graph, 0));
                CHECK(cudaGraphDestroy(graph));
                CHECK(cudaGraphLaunch(exec[mode], stream));
                CHECK(cudaStreamSynchronize(stream));
                Directory live;
                CHECK(cudaMemcpy(&live, dir, sizeof(live), cudaMemcpyDeviceToHost));
                require(live.count == misses && live.faults == misses, "forced misses");
                CHECK(cudaMemcpy(actual.data(), out, 4 * capacity, cudaMemcpyDeviceToHost));
                for (int t = 0; t < width; t++)
                    for (int j = 0; j < 4608; j++)
                        require(std::isfinite(actual[t * 9216 + j]), "missing or invalid result");
                if (!mode)
                    control = actual;
                else
                    require(!memcmp(control.data(), actual.data(), 4 * capacity), "cold result");
                if constexpr (Project) {
                    CHECK(cudaMemcpy(result.data(), dest, 4 * projection, cudaMemcpyDeviceToHost));
                    for (int j = 0; j < projection; ++j)
                        require(j < width * 9 * 2048 ? std::isfinite(result[j]) : std::isnan(result[j]),
                                "incomplete down or overwritten guard");
                    if (!mode)
                        reference = result;
                    else
                        require(!memcmp(result.data(), reference.data(), projection * 4), "down result");
                    fprintf(stderr, "width=%d misses=%d mode=%d words=%d passed=1\n", width, misses, mode,
                            width * 9 * 2048);
                }
                for (int j = 0; j < misses; j++) {
                    const int id = 160 + j;
                    require(live.slot[id] >= 96 && live.slot[id] < slots, "missing replacement");
                    for (int p = 0; p < 3; p++) {
                        const int stride = p == 2 ? down : gate;
                        CHECK(cudaMemcpy(plane.data(),
                                         bank.base + bank.offset(p, slots) + live.slot[id] * stride, stride,
                                         cudaMemcpyDeviceToHost));
                        require(!memcmp(plane.data(), host + bank.offset(p, 256) + id * stride, stride),
                                "bad plane");
                    }
                }
            }
            if (profile >= 0) {
                CHECK(cudaProfilerStart());
                CHECK(cudaGraphLaunch(exec[profile], stream));
                CHECK(cudaStreamSynchronize(stream));
                CHECK(cudaProfilerStop());
            } else if (misses != 64) {
                for (int p = 0; p < 8; ++p)
                    for (int idx = 0; idx < 3; idx++) {
                        int k = p % 2 ? 2 - idx : idx;
                        CHECK(cudaEventRecord(start, stream));
                        for (int r = 0; r < 6; ++r)
                            CHECK(cudaGraphLaunch(exec[k], stream));
                        CHECK(cudaEventRecord(stop, stream));
                        CHECK(cudaEventSynchronize(stop));
                        float ms;
                        CHECK(cudaEventElapsedTime(&ms, start, stop));
                        printf("%d,%d,%d,%d,%d,%.6f\n", Type, width, misses, p, k, ms * 1000 / 6);
                    }
                fflush(stdout);
            }
            for (auto e : exec)
                if (e)
                    CHECK(cudaGraphExecDestroy(e));
        }
    CHECK(cudaFree(bank.base));
    CHECK(cudaFreeHost(host));
    CHECK(cudaFree(dir));
    CHECK(cudaFree(ids));
    CHECK(cudaFree(peer));
    CHECK(cudaFree(coeff));
    CHECK(cudaFree(x));
    CHECK(cudaFree(scores));
    CHECK(cudaFree(out));
    CHECK(cudaFree(shared));
    if (dest)
        CHECK(cudaFree(dest));
    for (auto e : {start, stop, fork, join})
        CHECK(cudaEventDestroy(e));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaStreamDestroy(side));
}

int main(int argc, char **argv) try {
    if (argc == 2 && std::string(argv[1]) == "--project") {
        size_t free, total;
        CHECK(cudaMemGetInfo(&free, &total));
        require(free >= 22000ull * 1024 * 1024, "busy GPU");
        puts("type,width,misses,pass,mode,us");
        exercise<Q5K, true>(-1);
        return 0;
    }
    int profile = argc == 2 ? std::stoi(argv[1]) : -1;
    require(argc <= 2 && profile >= -1 && profile <= 2, "expected optional mode 0/1/2");
    puts("type,width,misses,pass,mode,us");
    exercise<Q4K>(profile);
    if (profile < 0)
        exercise<Q5K>(profile);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
