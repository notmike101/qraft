#include "../src/dflash.cuh"
#include <functional>
using namespace proposal;
struct Test {
    Arena arena;
    F q, k, v, pastK, pastV, raw, out;
    int2 *args;
    static constexpr int rows = 10240;
    Test() {
        arena.alloc(32 * MiB);
        q = arena.get<float>(128 * 128);
        k = arena.get<float>(8 * 256);
        v = arena.get<float>(8 * 256);
        pastK = arena.get<float>(rows * 256);
        pastV = arena.get<float>(rows * 256);
        raw = arena.get<float>(128 * 2056);
        out = arena.get<float>(128 * 128);
        std::mt19937 rng(4567);
        vector<float> temp(arena.used / 4);
        for (auto &f : temp)
            f = (int(rng() % 8191) - 4095) / 2017.f;
        CHECK(cudaMemcpy(arena.data, temp.data(), arena.used, cudaMemcpyHostToDevice));
        args = arena.get<int2>(1);
    }
    void offset(int pos) {
        int2 a = make_int2(0, pos);
        CHECK(cudaMemcpy(args, &a, sizeof(a), cudaMemcpyHostToDevice));
    }
    void dots() { dotScores<<<dim3(16, 128), 256>>>(q, k, pastK, raw, args); }
    void values() { gatherValues<<<128, 256>>>(raw, v, pastV, out, args); }
    template <int H, int W, int X> void grouped() {
        groupDots<H, W><<<dim3(X, 128 / H), 32 * W>>>(q, k, pastK, raw, args);
    }
    template <int H, int C, int U> void striped() {
        normalizeWindow<<<128, 256>>>(raw, args);
        stripeValues<H, C, U><<<dim3(128 / C, 128 / H), C * 2>>>(raw, v, pastV, out, args);
    }
    vector<float> read(F ptr, int n) {
        vector<float> result(n);
        CHECK(cudaMemcpy(result.data(), ptr, n * 4, cudaMemcpyDeviceToHost));
        return result;
    }
    using Op = std::pair<string, std::function<void()>>;
    float measure(Op &op, int loops) {
        cudaEvent_t a, b;
        CHECK(cudaEventCreate(&a));
        CHECK(cudaEventCreate(&b));
        op.second();
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < loops; i++)
            op.second();
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        CHECK(cudaEventDestroy(a));
        CHECK(cudaEventDestroy(b));
        return 1000 * ms / loops;
    }
    void run(bool profile) {
        vector<Op> d = {{"baseline", [&] { dots(); }}}, g = {{"baseline", [&] {
                                                                  dots();
                                                                  values();
                                                              }}};
#define DOT(H, W, X) d.push_back({#H "/" #W "/" #X, [&] { grouped<H, W, X>(); }})
        DOT(2, 8, 32);
        DOT(4, 8, 32);
        DOT(4, 4, 64);
        DOT(4, 4, 128);
        DOT(4, 8, 128);
        DOT(8, 4, 64);
        DOT(8, 4, 128);
        DOT(8, 8, 128);
        DOT(8, 4, 256);
        DOT(8, 2, 256);
#define VAL(H, C, U)                                                                                           \
    g.push_back({#H "/" #C "/" #U, [&] {                                                                       \
                     dots();                                                                                   \
                     striped<H, C, U>();                                                                       \
                 }})
        VAL(1, 32, 16);
        VAL(1, 64, 16);
        VAL(1, 32, 32);
        VAL(2, 32, 8);
        VAL(2, 32, 16);
        VAL(2, 64, 16);
        VAL(4, 32, 8);
        VAL(4, 32, 16);
        for (int pos : {0, 1, 7, 61, 504, 2050, 8191}) {
            offset(pos);
            CHECK(cudaMemset(raw, 0xff, 128 * 2056 * 4));
            dots();
            values();
            auto scores = read(raw, 128 * 2056), gold = read(out, 128 * 128);
            for (auto &op : d) {
                CHECK(cudaMemset(raw, 0xff, 128 * 2056 * 4));
                op.second();
                auto result = read(raw, 128 * 2056);
                require(!memcmp(result.data(), scores.data(), result.size() * 4), "score mismatch " + op.first);
            }
            for (auto &op : g) {
                CHECK(cudaMemset(out, 0xff, 128 * 128 * 4));
                op.second();
                auto result = read(out, 128 * 128);
                require(!memcmp(result.data(), gold.data(), result.size() * 4), "value mismatch " + op.first);
            }
        }
        puts("exact 7 offsets, 11 score paths and 9 attention paths");
        if (profile) {
            CHECK(cudaProfilerStart());
            grouped<4, 4, 64>();
            grouped<8, 4, 64>();
            values();
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
            return;
        }
        for (int i = 0; i < 7; i++) {
            for (auto paths : {&d, &g}) {
                for (auto &op : *paths)
                    printf("%d %s %s %.3f\n", i, paths == &d ? "scores" : "both", op.first.c_str(),
                           measure(op, 96));
                std::reverse(paths->begin(), paths->end());
            }
        }
    }
};
int main(int argc, char **argv) try {
    Test test;
    test.run(argc > 1);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
