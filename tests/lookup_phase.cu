// Replay only the bank directory. No weights, payload transfers or decoding.
#include "../src/residency.cuh"
#include <cmath>
#include <numeric>

namespace {
constexpr int layers = 40, steps = 2696;
struct Batch {
    int phase, width;
    Byte ids[layers][64], misses[3][layers];
};
struct State {
    Directory dir[layers];
    float local[2][layers][256];
};
struct Work {
    float logits[8][256], coeff[64];
    int ids[64], peer[192];
};
struct Prior {
    int capacity[layers], rank[layers][256];
    float heat[layers][256];
};
struct Fixture {
    Prior init;
    Batch batch[steps];
};

// Use distinct scores to recover the original order. Scalar selection was
// already complete in the engine before calling lookupBank.
__global__ void prepare(Work *work, const Batch *batch) {
    int i = threadIdx.x, l = blockIdx.x;
    auto &w = work[l];
    if (batch->width == 1) {
        if (i < 8) w.ids[i] = batch->ids[l][i];
        return;
    }
    for (int t = 0; t < batch->width; ++t) w.logits[t][i] = 0;
    __syncthreads();
    if (i < batch->width * 8)
        w.logits[i / 8][batch->ids[l][i]] = float(8 - i % 8);
}

cudaGraphExec_t capture(cudaStream_t s, State *state, Work *work, int mode, int phase, int width) {
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    float decay = mode ? float(std::pow(.999, width)) : .999f;
    for (int l = 0; l < layers; ++l) {
        Directory *d = &state->dir[l];
        F local = mode == 2 ? state->local[phase][l] : nullptr;
        auto &w = work[l];
        if (width == 1) {
            lookupBank<<<1, 256, 0, s>>>(d, w.ids, decay, 8, nullptr, nullptr, nullptr, nullptr, local);
        } else if (width == 2) {
            if (mode)
                lookupBank<true, false, true, true, true, true><<<1, 256, 0, s>>>(
                    d, w.ids, decay, width * 8, w.peer, w.logits[0], w.coeff, nullptr, local);
            else
                lookupBank<true, false, true, true, false, true><<<1, 256, 0, s>>>(
                    d, w.ids, decay, width * 8, w.peer, w.logits[0], w.coeff);
        } else {
            if (mode)
                lookupBank<true, true, true, true, true, true><<<1, 256, 0, s>>>(
                    d, w.ids, decay, width * 8, w.peer, w.logits[0], w.coeff, nullptr, local);
            else
                lookupBank<true, true, true, true, false, true><<<1, 256, 0, s>>>(
                    d, w.ids, decay, width * 8, w.peer, w.logits[0], w.coeff);
        }
    }
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamEndCapture(s, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(cudaGraphDestroy(graph));
    return exec;
}

void validate(const Batch &b, int mode, const State &prev, const State &next, const Work *work) {
    for (int l = 0; l < layers; ++l) {
        auto &d = next.dir[l];
        auto &old = prev.dir[l];
        require(d.count == b.misses[mode][l] && d.faults == old.faults + d.count &&
                d.calls == old.calls + b.width, "miss or position mismatch");
        require(d.limit == old.limit && d.loaded == d.limit && !d.keep, "capacity");
        bool active[256]{}, occupied[256]{}, missing[256]{};
        for (int i = 0; i < d.count; ++i) {
            int e = d.missing[i];
            require(unsigned(e) < 256 && !missing[e], "missing list");
            missing[e] = true;
        }
        for (int i = 0; i < b.width * 8; ++i) {
            int e = b.ids[l][i];
            active[e] = true;
            require(d.slot[e] >= 0 && d.slot[e] == work[l].ids[i], "wrong active slot");
            require(old.slot[e] < 0 || d.slot[e] == old.slot[e], "evicted active expert");
        }
        int live = 0;
        for (int e = 0; e < 256; ++e) {
            require(missing[e] == (active[e] && old.slot[e] < 0), "wrong fill");
            int k = d.slot[e];
            require(k >= -1 && k < d.limit, "slot bounds");
            if (k >= 0) {
                require(!occupied[k] && (missing[e] || old.slot[e] == k), "invalid assignment");
                occupied[k] = true;
                ++live;
            }
        }
        require(live == d.limit, "slot count");
    }
    for (int p = 0; p < 2; ++p)
        if (mode != 2 || p != b.phase % 2)
            require(!memcmp(prev.local[p], next.local[p], sizeof(prev.local[p])), "inactive phase");
}
template<class T> T *allocate(size_t n = 1) {
    T *p;
    CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
void guard() {
    size_t available, total;
    CHECK(cudaMemGetInfo(&available, &total));
    require(available >= (640ull << 20), "VRAM guard");
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 3, "lookup_phase fixture.bin forward|reverse|profile");
    string order = argv[2];
    bool profile = order == "profile";
    require(profile || order == "forward" || order == "reverse", "order");
    Mapping file(argv[1]);
    require(file.size == sizeof(Fixture), "fixture size");
    const auto &data = *reinterpret_cast<const Fixture *>(file.p);
    static State init{}, prev, next;
    static Work host[layers];
    for (int l = 0; l < layers; ++l) {
        auto &d = init.dir[l];
        d.loaded = d.limit = data.init.capacity[l];
        require(d.limit >= 64 && d.limit <= 256, "capacity");
        bool seen[256]{};
        for (int e = 0; e < 256; ++e) {
            int r = data.init.rank[l][e];
            require(unsigned(r) < 256 && !seen[r], "rank");
            seen[r] = true;
            d.slot[e] = r < d.limit ? r : -1;
            d.heat[e] = init.local[0][l][e] = init.local[1][l][e] = data.init.heat[l][e];
        }
    }
    guard();
    auto state = allocate<State>();
    auto work = allocate<Work>(layers);
    auto batches = allocate<Batch>(steps);
    CHECK(cudaMemcpy(batches, data.batch, sizeof(data.batch), cudaMemcpyHostToDevice));
    cudaStream_t s;
    cudaEvent_t start, end;
    CHECK(cudaStreamCreate(&s));
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    cudaGraphExec_t graphs[3][2][9]{};
    for (const auto &b : data.batch) {
        require(unsigned(b.phase) < 8 && b.width >= 1 && b.width <= 8, "invalid group");
        for (int m = 0; m < 3; ++m) {
            auto &g = graphs[m][b.phase % 2][b.width];
            if (!g) g = capture(s, state, work, m, b.phase % 2, b.width);
        }
    }
    guard();
    auto run = [&](int round, int m) {
        bool check = round == -2;
        CHECK(cudaMemcpy(state, &init, sizeof(init), cudaMemcpyHostToDevice));
        prev = init;
        CHECK(cudaEventRecord(start, s));
        for (int i = 0; i < steps; ++i) {
            auto &b = data.batch[i];
            prepare<<<layers, 256, 0, s>>>(work, batches + i);
            CHECK(cudaGraphLaunch(graphs[m][b.phase % 2][b.width], s));
            if (check) {
                CHECK(cudaMemcpyAsync(&next, state, sizeof(next), cudaMemcpyDeviceToHost, s));
                CHECK(cudaMemcpyAsync(host, work, sizeof(host), cudaMemcpyDeviceToHost, s));
                CHECK(cudaStreamSynchronize(s));
                validate(b, m, prev, next, host);
                prev = next;
            }
        }
        CHECK(cudaEventRecord(end, s));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, end));
        CHECK(cudaMemcpy(&next, state, sizeof(next), cudaMemcpyDeviceToHost));
        int misses = 0;
        for (int l = 0; l < layers; ++l) {
            int expected = 0;
            for (auto &b : data.batch) expected += b.misses[m][l];
            require(next.dir[l].faults == expected, "reset failure");
            misses += expected;
        }
        guard();
        printf("%s,%d,%d,%d,%.6f\n", order.c_str(), round, m, misses, ms);
        fflush(stdout);
    };
    printf("order,round,mode,fills,ms\n");
    constexpr int schedule[6][3] = {{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
    for (int r = profile ? 0 : -2; r < (profile ? 1 : 6); ++r)
        for (int i = 0; i < 3; ++i)
            run(r, schedule[r < 0 ? 0 : r][order == "reverse" ? 2 - i : i]);
    for (auto &m : graphs)
        for (auto &p : m)
            for (auto g : p)
                if (g) CHECK(cudaGraphExecDestroy(g));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaStreamDestroy(s));
    CHECK(cudaFree(batches));
    CHECK(cudaFree(work));
    CHECK(cudaFree(state));
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
