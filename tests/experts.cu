#include "../src/engine.cuh"
#include "fields.cuh"
#include <random>
#include <cuda_profiler_api.h>

template <int T, int D> void test(Weights &w, int layer, bool profile) {
    Arena mem;
    mem.alloc(128 * MiB);
    int gate = T == Q4K ? 589824 : 720896, down = D == Q5K ? 720896 : 860160;
    Bank bank{nullptr, mem.get<Byte>(8 * (gate * 2 + down)), gate, down, 8};
    auto base = mem.get<Byte>(8 * bank.bytes());
    auto ctrl = mem.get<Directory>(1);
    auto ids = mem.get<int>(8);
    auto temp = mem.get<Byte>(2048 * 512 * 2);
    F input = mem.get<float>(2048), act = mem.get<float>(9216), out = mem.get<float>(9 * 2048);
    vector<float> h(2048);
    std::mt19937 rng(88);
    for (auto &x : h)
        x = (int(rng() % 98768) - 49384) / 32001.f;
    CHECK(cudaMemcpy(input, h.data(), 8192, cudaMemcpyHostToDevice));
    Directory d{};
    for (int i = 0; i < 8; i++)
        d.slot[i] = 7 - i;
    CHECK(cudaMemcpy(ctrl, &d, sizeof(d), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ids, d.slot, 32, cudaMemcpyHostToDevice));
    B shared[3]{};
    for (int k = 0; k < 3; k++) {
        string role = string("blk.") + std::to_string(layer) + ".ffn_" +
                      (k == 0   ? "gate"
                       : k == 1 ? "up"
                                : "down");
        auto t = w.a.tensors.at(role + "_shexp.weight");
        require(t.type == Q8, "type");
        auto dest = mem.get<Byte>(t.bytes);
        CHECK(cudaMemcpy(temp, t.host, t.bytes, cudaMemcpyHostToDevice));
        packQ8<<<1024, 256>>>(temp, dest, 8192);
        shared[k] = dest;
        auto expert = w.a.tensors.at(role + "_exps.weight");
        require(expert.type == (k == 2 ? D : T), "format");
        int stride = k == 2 ? down : gate;
        CHECK(cudaMemcpy(base + k * gate * 8, expert.host, 8 * stride, cudaMemcpyHostToDevice));
    }
    auto load = [&](bool planes, bool codes = false) {
        for (int k = 0; k < 3; k++) {
            int stride = k == 2 ? down : gate;
            Bank a{base + k * gate * 8, bank.base + k * gate * 8, stride, stride, 8};
            if (codes)
                loadPackedBank<false, true><<<dim3(32, 8, 1), 128>>>(a, ctrl, true, false);
            else
                loadPackedBank<<<dim3(32, 8, 1), 128>>>(a, ctrl, true, planes);
        }
        CHECK(cudaDeviceSynchronize());
    };
    if (profile) {
        load(false);
        CHECK(cudaProfilerStart());
        upActivation<T, true, 4><<<2304, 128>>>(bank, shared[0], shared[1], input, act, ids);
        jointDown<D, 1><<<2048, 288>>>(bank, shared[2], act, out, ids, input, input + 8);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    vector<float> up, lower;
    F tmp = mem.get<float>(9 * 2048);
    bool combined = false;
    auto measure = [&](const char *label, bool first, auto op) {
        F y = first ? act : out;
        auto &gold = first ? up : lower;
        vector<float> v(first ? 4608 : combined ? 2048 : 9 * 2048);
        CHECK(cudaMemset(y, 0, v.size() * 4));
        op();
        CHECK(cudaMemcpy(v.data(), y, 4 * v.size(), cudaMemcpyDeviceToHost));
        if (gold.empty())
            gold = v;
        require(!memcmp(gold.data(), v.data(), 4 * v.size()), "expert bits");
        cudaEvent_t a, b;
        CHECK(cudaEventCreate(&a));
        CHECK(cudaEventCreate(&b));
        vector<float> times;
        for (int k = 0; k < 7; k++) {
            CHECK(cudaEventRecord(a));
            for (int j = 0; j < 120; j++)
                op();
            CHECK(cudaEventRecord(b));
            CHECK(cudaEventSynchronize(b));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, a, b));
            times.push_back(1000 * ms / 120);
        }
        std::sort(times.begin(), times.end());
        printf("layer %d %s exact=%zu us=%.4f min=%.4f max=%.4f\n", layer, label, v.size(), times[3], times[0],
               times[6]);
        fflush(stdout);
        CHECK(cudaEventDestroy(a));
        CHECK(cudaEventDestroy(b));
    };
#define TRY(U, P, W)                                                                                           \
    measure("up" #U " plane" #P " warps" #W, true, [&] {                                                       \
        upActivation<T, true, U, P, W><<<9216 / W, 32 * W>>>(bank, shared[0], shared[1], input, act, ids);     \
    })
#define DOWN(P)                                                                                                \
    measure("down" #P, false,                                                                                  \
            [&] { bankDown<D, true, true, P><<<4608, 128>>>(bank, shared[2], act, out, out + 16384, ids); })
    load(false);
    TRY(2, false, 4);
    DOWN(false);
    TRY(4, false, 4);
    TRY(8, false, 4);
#define WARP(U, W)                                                                                             \
    measure("warp" #U "w" #W, true, [&] {                                                                      \
        upActivation<T, true, U, false, W, true>                                                               \
            <<<9216 / W, 32 * W>>>(bank, shared[0], shared[1], input, act, ids);                               \
    })
    WARP(1, 2);
    WARP(2, 2);
    WARP(1, 4);
    WARP(2, 4);
    WARP(1, 8);
    WARP(2, 8);
    WARP(2, 6);
    WARP(2, 12);
    TRY(4, false, 8);
    TRY(4, false, 2);
    TRY(4, false, 4);
#define PAIR(U, W)                                                                                             \
    measure("pair" #U "w" #W, true,                                                                            \
            [&] { pairUp<T, U, W><<<4608 / W, 32 * W>>>(bank, shared[0], shared[1], input, act, ids); })
    PAIR(1, 2);
    PAIR(2, 2);
    PAIR(4, 2);
    PAIR(1, 4);
    PAIR(2, 4);
    PAIR(4, 4);
    PAIR(1, 8);
    PAIR(2, 8);
    PAIR(4, 8);
    TRY(4, false, 4);
    load(true);
    TRY(1, true, 4);
    TRY(2, true, 4);
    TRY(4, true, 4);
    TRY(8, true, 4);
    TRY(2, true, 2);
    TRY(4, true, 2);
    TRY(8, true, 2);
    TRY(2, true, 8);
    TRY(4, true, 8);
    TRY(8, true, 8);
    DOWN(true);
    load(false);
    TRY(2, false, 4);
    DOWN(false);
    combined = true;
    lower.clear();
    auto baseline = [&] {
        bankDown<D, true, true><<<4608, 128>>>(bank, shared[2], act, tmp, tmp + 16384, ids);
        weighted<<<8, 256>>>(tmp, input, tmp + 16384, input + 8, out);
    };
    measure("standard", false, baseline);
    measure("joint1", false,
            [&] { jointDown<D, 1><<<2048, 288>>>(bank, shared[2], act, out, ids, input, input + 8); });
    measure("joint2", false,
            [&] { jointDown<D, 2><<<1024, 576>>>(bank, shared[2], act, out, ids, input, input + 8); });
    if constexpr (D == Q5K) {
        measure("down-warp1", false, [&] {
            jointDown<D, 1, true><<<2048, 288>>>(bank, shared[2], act, out, ids, input, input + 8);
        });
        measure("down-warp2", false, [&] {
            jointDown<D, 2, true><<<1024, 576>>>(bank, shared[2], act, out, ids, input, input + 8);
        });
    }
    measure("standard", false, baseline);
    load(false, true);
    auto cycle = [&](const char *label, auto op) {
        cudaStream_t stream;
        CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cudaGraph_t g;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int it = 0; it < 64; it++)
            op(stream);
        CHECK(cudaStreamEndCapture(stream, &g));
        cudaGraphExec_t exec;
        CHECK(cudaGraphInstantiate(&exec, g, 0));
        CHECK(cudaGraphLaunch(exec, stream));
        CHECK(cudaStreamSynchronize(stream));
        vector<float> v(4608);
        CHECK(cudaMemcpy(v.data(), act, 4 * v.size(), cudaMemcpyDeviceToHost));
        require(!memcmp(v.data(), up.data(), 4 * v.size()), "fields bits");
        cudaEvent_t a, b;
        CHECK(cudaEventCreate(&a));
        CHECK(cudaEventCreate(&b));
        vector<float> samples;
        for (int it = 0; it < 7; it++) {
            CHECK(cudaEventRecord(a, stream));
            for (int r = 0; r < 3; r++)
                CHECK(cudaGraphLaunch(exec, stream));
            CHECK(cudaEventRecord(b, stream));
            CHECK(cudaEventSynchronize(b));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, a, b));
            samples.push_back(ms * 1000 / 192);
        }
        std::sort(samples.begin(), samples.end());
        printf("fields %d %s exact=%zu us=%.4f min=%.4f max=%.4f\n", layer, label, v.size(), samples[3],
               samples[0], samples[6]);
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(g));
        CHECK(cudaEventDestroy(a));
        CHECK(cudaEventDestroy(b));
        CHECK(cudaStreamDestroy(stream));
    };
    cycle("mode0", [&](cudaStream_t s) {
        fieldsUp<0, T, true, 4, false, 4, false, true>
            <<<2304, 128, 0, s>>>(bank, shared[0], shared[1], input, act, ids);
    });
    cycle("mode1", [&](cudaStream_t s) {
        fieldsUp<1, T, true, 4, false, 4, false, true>
            <<<2304, 128, 0, s>>>(bank, shared[0], shared[1], input, act, ids);
    });
    cycle("mode2", [&](cudaStream_t s) {
        fieldsUp<2, T, true, 4, false, 4, false, true>
            <<<2304, 128, 0, s>>>(bank, shared[0], shared[1], input, act, ids);
    });
    cycle("mode3", [&](cudaStream_t s) {
        fieldsUp<3, T, true, 4, false, 4, false, true>
            <<<2304, 128, 0, s>>>(bank, shared[0], shared[1], input, act, ids);
    });
    cycle("mode4", [&](cudaStream_t s) {
        fieldsUp<4, T, true, 4, false, 4, false, true>
            <<<2304, 128, 0, s>>>(bank, shared[0], shared[1], input, act, ids);
    });
    cycle("mode5", [&](cudaStream_t s) {
        fieldsUp<5, T, true, 4, false, 4, false, true>
            <<<2304, 128, 0, s>>>(bank, shared[0], shared[1], input, act, ids);
    });
    cycle("mode0", [&](cudaStream_t s) {
        fieldsUp<0, T, true, 4, false, 4, false, true>
            <<<2304, 128, 0, s>>>(bank, shared[0], shared[1], input, act, ids);
    });
    for (int it = 0; it < 2; it++) {
        load(false, false);
        TRY(4, false, 4);
        measure("old_down", false,
                [&] { jointDown<D, 1><<<2048, 288>>>(bank, shared[2], act, out, ids, input, input + 8); });
        load(false, true);
#define CODES(U)                                                                                               \
    measure("codes" #U, true, [&] {                                                                            \
        upActivation<T, true, U, false, 4, false, true>                                                        \
            <<<2304, 128>>>(bank, shared[0], shared[1], input, act, ids);                                      \
    })
        CODES(4);
        CODES(2);
        CODES(8);
#undef CODES
        measure("codes_down", false, [&] {
            jointDown<D, 1, false, true><<<2048, 288>>>(bank, shared[2], act, out, ids, input, input + 8);
        });
    }
}
int main(int argc, char **) try {
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free > 20ull * 1024 * MiB, "GPU busy");
    Weights w("C:/models/Qwen4-35B-A3B");
    test<Q4K, Q5K>(w, 0, argc > 1);
    test<Q5K, Q6K>(w, 25, argc > 1);
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}