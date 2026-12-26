// Isolated prefill kernel diagnostics at 150K occupied tokens. This executable
// never generates an answer. The untimed prefix fixture is identical in both arms.
#include "../src/fixture.h"
#include <cuda_profiler_api.h>
#include <cstdio>
#include <memory>
int main(int argc, char **argv) try {
    string mode = argc == 2 ? argv[1] : "";
    bool q8 = mode == "--batch-q8" || mode == "--q8-profile";
    bool dense = q8 || mode == "--float-profile" || mode == "--float-matrices";
    bool packed = dense || mode == "--packed-profile";
    bool fastTest = packed || mode == "--fast-attn" || mode == "--fast-profile";
    bool profile = (packed && mode != "--float-matrices" && mode != "--batch-q8") || mode == "--profile" ||
                   mode == "--fast-profile";
    require(fastTest || profile || argc == 1,
            "use --batch-q8, --q8-profile, --float-profile, --float-matrices, --fast-attn, "
            "--fast-profile, --packed-profile, --profile or no arguments");
    constexpr int start = 150000, chunk = 256, cap = start + 2 * chunk + 1;
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free > 22000 * MiB, "occupied GPU");
    Weights w("C:/models/Qwen4-35B-A3B");
    vector<int> prompt(start);
    std::ifstream in("results/v6-input.bin", std::ios::binary);
    in.read((char *)prompt.data(), start * 4);
    require(in.good(), "prompt input");
    HostWorkers team(8);
    DeviceModel model(w, Engine::bytes(cap, chunk) + Checkpoint::budget + 210 * MiB + 64 * MiB, -1, false, true,
                      210 * MiB, false, false, &team, packed);
    prefill.staging = model.poolBase + model.poolSize;
    model.pack(prefill.staging);
    model.packOutput(prefill.staging);
    prefill.reuse = prefill.gather = prefill.tiles = prefill.scatter = prefill.splitTiles = true;
    prefill.square = prefill.denseScatter = prefill.stripes = prefill.packed = prefill.expertMatrix = true;
    Arena aux;
    aux.alloc(8 * MiB);
    Engine e(model, cap, chunk, true);
    e.bankMode = e.groupedMode = e.warpSelect = e.sweepMode = e.pipeline = e.regSelect = e.prepIndex = true;
    e.blockSelect = e.wide = e.fusedHc = e.fusedExperts = e.tileKV = e.headLayout = true;
    e.groupScores = true;
    e.enableOverlap();
    e.hostWorkers = &team;
    Checkpoint cp(e, nullptr, false);
    fixture(cp, prompt, "results/prefix-150000.bin", true);
    auto ids = prompt;
    ids.insert(ids.end(), prompt.begin() + start - 513, prompt.end());
    std::map<int, cudaGraphExec_t> other;
    vector<Byte> ref;
    auto step = [&](bool arm, bool trace, bool compare) {
        require(cp.restore(ids) == start, "prefix");
        e.fastAttention = dense || (arm && fastTest);
        prefill.floatMatrices = q8 || (dense && arm);
        prefill.batchQ8 = q8 && arm;
        prefill.stripeScratch = arm && !fastTest ? reinterpret_cast<float4 *>(aux.data) : nullptr;
        if (arm)
            e.graphs.swap(other);
        if (trace)
            CHECK(cudaProfilerStart());
        double t = now();
        int n = e.sweep(ids, start, cap - start);
        double ms = 1000 * (now() - t);
        if (trace)
            CHECK(cudaProfilerStop());
        if (arm)
            e.graphs.swap(other);
        require(n == 512, "sweep count");
        if (compare) {
            vector<Byte> state;
            auto add = [&](const void *src, size_t bytes) {
                size_t old = state.size();
                state.resize(old + bytes);
                CHECK(cudaMemcpy(state.data() + old, src, bytes, cudaMemcpyDeviceToHost));
            };
            add(e.state, sizeof(Recurrent));
            add(e.work->res, chunk * 8192 * 4);
            for (int i = 0; i < 10; ++i) {
                add((B)e.cache[i].kv + size_t(start) * 2048, n * 2048);
                add((B)e.cache[i].index + (start / 4) * 256, (n / 4) * 256);
            }
            if (ref.empty())
                ref = state;
            require(state == ref, "prefill recurrent, KV, pooled index or residual difference");
        }
        CHECK(cudaMemGetInfo(&free, &total));
        require(free >= 640 * MiB, "prefill headroom");
        printf("prefill_diagnostic arm=%d window=%d ms=%.4f checked_bytes=%zu free=%zu\n", int(arm), n, ms,
               compare ? ref.size() : 0, free);
        fflush(stdout);
    };
    step(profile && fastTest, false, true);
    if (profile)
        step(fastTest, true, true);
    else {
        step(true, false, true);
        for (int arm : {0, 1, 1, 0, 0, 1, 1, 0})
            step(arm, false, true);
    }
    if (const char *path = std::getenv("QWEN_SWEEP_STATE")) {
        require(profile && fastTest && !ref.empty(), "state export needs --fast-profile or --packed-profile");
        std::ifstream existing(path, std::ios::binary);
        require(!existing, "sweep output exists");
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(ref.data()), ref.size());
        out.close();
        require(out.good(), "state export failed");
    }
    for (auto &item : other)
        CHECK(cudaGraphExecDestroy(item.second));
    return 0;
} catch (std::exception &err) {
    fprintf(stderr, "sweep failed %s\n", err.what());
    return 1;
}