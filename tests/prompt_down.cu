// Time the full routed SiLU product and both down-projection launches.
// Keep checkpoint route frequencies confined to the offline test.
#include "../src/engine.cuh"
#include "../src/host_pack.h"
#include <cuda_profiler_api.h>
#include <random>

constexpr int arms = 8;
template <int Type, int Layout, int Rows, int Mode>
void packedDown(const Groups *groups, B w, F gate, C up, F scratch, F y, int b) {
    constexpr int pack = Type == Q5K ? 2 : 3, bytes = Type == Q5K ? 352 : 420;
    if constexpr (Layout == 0) {
        // Same in-place launch as v60. Restore the test input outside timing.
        swiglu<<<16*b, 256>>>(gate, up);
        scratch = gate;
    } else {
        int rows = Layout == 1 ? 2*b : LongDownRows + 256;
        activateDown<Layout == 2><<<dim3(2, rows), 256>>>(groups, gate, up, reinterpret_cast<float4 *>(scratch));
    }
    matrixExpert<Type, Rows, Type == Q5K, 8, true, 1, false, Layout == 1, pack, 512, Mode, Layout == 2>
        <<<dim3(512/Rows, b+96), 128>>>(groups, w, scratch, y, 512, 2048, bytes, true);
    matrixExpert<Type, 8, Type == Q5K, 4, true, 1, true, Layout == 1, pack, 512, Mode, Layout == 2>
        <<<dim3(64, 256), 128>>>(groups, w, scratch, y, 512, 2048, bytes, true);
}

template <int T>
void measure(Weights &model, int layer, int seed, int profile, const int *counts) {
    constexpr int bits = T == Q5K ? 5 : 6, stride = T == Q5K ? 352 : 420;
    auto t = model.a.tensors.at("blk." + std::to_string(layer) + ".ffn_down_exps.weight");
    require(t.type == T && t.rows == 2048 && t.cols == 512 && t.bytes == size_t(stride)*2048*256, "shape");
    Arena mem;
    mem.alloc(512*MiB);
    auto raw = mem.get<Byte>(t.bytes), packed = mem.get<Byte>(t.bytes);
    auto groups = mem.get<Groups>(1);
    auto gate = mem.get<float>(256*4096), up = mem.get<float>(256*4096), copy = mem.get<float>(256*4096);
    auto x = mem.get<float>(240*12288), y = mem.get<float>(256*8*2048);
    CHECK(cudaMemcpy(raw, t.host, t.bytes, cudaMemcpyHostToDevice));
    vector<Byte> host(t.bytes);
    if constexpr (T == Q6K)
        packSignedSix(host.data(), t.host, t.bytes/6720);
    else
        packHostBlocks<true>(host.data(), t.host, t.bytes/176);
    CHECK(cudaMemcpy(packed, host.data(), t.bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int b : {256, 240}) {
        std::mt19937 rng(seed);
        std::discrete_distribution<int> pick(counts, counts + 256);
        auto h = std::make_unique<Groups>();
        for (int i = 0; i < b; ++i) {
            bool used[256] = {};
            for (int k = 0; k < 8; ++k) {
                int e;
                do { e = pick(rng); } while (used[e]);
                used[e] = true;
                h->rows[e][h->count[e]++] = 8*i + k;
            }
        }
        CHECK(cudaMemcpy(groups, h.get(), sizeof(Groups), cudaMemcpyHostToDevice));
        scheduleTails<<<1, 256>>>(groups);
        CHECK(cudaMemcpy(h.get(), groups, sizeof(Groups), cudaMemcpyDeviceToHost));
        require(h->used <= b+96 && h->shortCount <= 256, "schedule");
        vector<float> input(b*4096), out(b*8*2048), ref(out.size());
        for (auto dst : {gate, up}) {
            for (auto &v : input)
                v = (int(rng()%20379)-10189)/3611.f;
            CHECK(cudaMemcpy(dst, input.data(), input.size()*4, cudaMemcpyHostToDevice));
        }
        auto reset = [&] { CHECK(cudaMemcpyAsync(copy, gate, input.size()*4, cudaMemcpyDeviceToDevice)); };
        auto run = [&](int arm) {
            switch (arm) {
            case -1:
                swiglu<<<16*b, 256>>>(copy, up);
                launchSplit<T, true>(nullptr, groups, raw, copy, y, 512, 2048, stride, true, b);
                break;
#define TRY(I,L,R,M) case I: packedDown<T, L, R, M>(groups, packed, copy, up, x, y, b); break
                TRY(0, 0, 4, T == Q5K ? 2 : 3);
                TRY(1, 0, 8, T == Q5K ? 2 : 3);
                TRY(2, 1, 4, T == Q5K ? 2 : 3);
                TRY(3, 1, 8, T == Q5K ? 2 : 3);
                TRY(4, 2, 4, T == Q5K ? 2 : 3);
                TRY(5, 2, 8, T == Q5K ? 2 : 3);
                TRY(6, 2, 4, T == Q5K ? 1 : 5);
                TRY(7, 2, 8, T == Q5K ? 1 : 5);
#undef TRY
            }
        };
        for (int arm = -1; arm < arms; ++arm) {
            reset();
            CHECK(cudaMemset(y, arm < 0 ? 254 : 255, out.size()*4));
            run(arm);
            CHECK(cudaMemcpy(arm < 0 ? ref.data() : out.data(), y, out.size()*4, cudaMemcpyDeviceToHost));
            if (arm >= 0)
                require(!memcmp(ref.data(), out.data(), out.size()*4), "prompt down mismatch");
        }
        if (profile) {
            for (int arm : {0, profile}) {
                reset();
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaProfilerStart());
                run(arm);
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaProfilerStop());
            }
            break;
        }
        for (int pass = -1; pass < 12; ++pass) {
            for (int j = 0; j < arms; ++j) {
                int arm = pass % 2 ? arms - 1 - j : j;
                float sum = 0;
                for (int rep = 0; rep < 8; ++rep) {
                    reset();
                    CHECK(cudaEventRecord(start));
                    run(arm);
                    CHECK(cudaEventRecord(stop));
                    CHECK(cudaEventSynchronize(stop));
                    float ms;
                    CHECK(cudaEventElapsedTime(&ms, start, stop));
                    sum += ms;
                }
                if (pass >= 0)
                    printf("%d,%d,%d,%d,%d,%d,%zu,%d,%d,%.4f\n", bits, layer, seed, b, h->used,
                           h->shortCount, ref.size(), pass, arm, sum*125);
            }
            fflush(stdout);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}

int main(int argc, char **argv) try {
    require(argc == 2 || argc == 4, "usage: prompt_down seed [5|6 arm]");
    int seed = std::stoi(argv[1]), bits = argc == 4 ? std::stoi(argv[2]) : 0;
    int arm = argc == 4 ? std::stoi(argv[3]) : 0;
    require(argc == 2 || ((bits == 5 || bits == 6) && arm > 0 && arm < arms), "invalid probe");
    size_t available, total;
    CHECK(cudaMemGetInfo(&available, &total));
    require(available >= 23000*MiB, "GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    int counts[40][256];
    std::ifstream f("results/prefix-150000.bin", std::ios::binary);
    f.seekg(-std::streamoff(sizeof(counts)+8), std::ios::end);
    f.read(reinterpret_cast<char *>(counts), sizeof(counts));
    require(f.good(), "route frequency file");
    for (auto &row : counts) {
        int sum = 0, used = 0;
        for (int n : row) {
            require(n >= 0 && n <= 150000, "invalid frequency");
            sum += n;
            used += n > 0;
        }
        require(used >= 8 && sum == 1200000, "route sample");
    }
    puts("bits,layer,seed,batch,long_tiles,short_tiles,exact_floats,pass,arm,us");
    if (bits != 6)
        measure<Q5K>(model, 0, seed, arm, counts[0]);
    if (bits != 5)
        measure<Q6K>(model, 25, seed, arm, counts[25]);
    return 0;
} catch (const std::exception &err) {
    fprintf(stderr, "%s\n", err.what());
    return 1;
}
