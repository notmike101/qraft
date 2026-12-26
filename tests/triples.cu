// Capture both routed products on real target inputs. Retain the exact
// slot order consumed by weighted() even when an expert occurs three times.
#include "../src/qsa.cuh"
#include "../src/kvfifo.cuh"
#include "../src/grouped.cuh"
#include "../src/decode.cuh"
#include <cuda_profiler_api.h>
struct GateRows {
    float input[8 * 2048], mid[8 * 9216], expected[8 * 18432], result[8 * 18432];
    int slots[64], peers[64], grouped[64];
};
struct Layer {
    Bank bank;
    B gate, up, down;
};
static Layer weights[40];
static GateRows *recorded;
static void captureUp(int l, cudaStream_t s, Bank bank, B g, B u, C x, C, const int *slots, const int *peers,
                      int b) {
    if (!recorded)
        return;
    weights[l] = {bank, g, u, nullptr};
    auto p = recorded + l;
    CHECK(cudaMemcpyAsync(p->input, x, b * 2048 * 4, cudaMemcpyDeviceToDevice, s));
    CHECK(cudaMemcpyAsync(p->slots, slots, b * 8 * 4, cudaMemcpyDeviceToDevice, s));
    CHECK(cudaMemcpyAsync(p->peers, peers, b * 8 * 4, cudaMemcpyDeviceToDevice, s));
}
static void captureDown(int l, cudaStream_t s, Bank, B down, C, C routed, C shared, const int *, const int *,
                        int b) {
    if (!recorded)
        return;
    weights[l].down = down;
    auto p = recorded + l;
    CHECK(cudaMemcpyAsync(p->expected, routed, b * 8 * 2048 * 4, cudaMemcpyDeviceToDevice, s));
    CHECK(cudaMemcpyAsync(p->expected + b * 8 * 2048, shared, b * 2048 * 4, cudaMemcpyDeviceToDevice, s));
}
#define Q4_TEST_GATE_CAPTURE captureUp
#define Q4_TEST_DOWN_CAPTURE captureDown
#include "../src/fixture.h"

// Exact three-column kernels for width three, mixed kernels for larger blocks.
template <int Triple, bool Group> static void products(int layer, int b, bool regroup, cudaStream_t s) {
    auto h = weights[layer];
    auto p = recorded + layer;
    const int *peers = regroup ? p->grouped : p->peers;
    dim3 grid(128, 9 * b), upGrid(128, Group ? 8 * b + (b + 1) / 2 : 9 * b);
    if (h.bank.gate == 589824)
        tiledGate<Q4K, 128, 8, 4, 5, Group ? 2 : 1, Group ? 2 : 0, Group ? 8 : 4, 2, Triple>
            <<<upGrid, 128, 0, s>>>(h.bank, h.gate, h.up, p->input, p->mid, p->slots, peers, 8 * b);
    else
        tiledGate<Q5K, 128, 8, 2, 5, Group ? 2 : 1, Group ? 2 : 0, Group ? 8 : 4, 0, Triple>
            <<<upGrid, 128, 0, s>>>(h.bank, h.gate, h.up, p->input, p->mid, p->slots, peers, 8 * b);
    if (h.bank.down == 720896)
        rowDown<Q5K, 128, 7, 2, 5, 4, 0, 2, 4, Triple><<<grid, 128, 0, s>>>(
            h.bank, h.down, p->mid, p->result, p->result + 8 * b * 2048, p->slots, peers, 8 * b);
    else
        rowDown<Q6K, 128, 5, 2, 14, 4, 0, 2, 4, Triple><<<grid, 128, 0, s>>>(
            h.bank, h.down, p->mid, p->result, p->result + 8 * b * 2048, p->slots, peers, 8 * b);
}

// The capture supplies the physical IDs after the layer has remapped routes.
// Derive the equivalent descriptors independently for every expert and compare
// the originals before timing. No precomputed descriptors go into generation.
static int descriptor(const int *slots, int n, int i, int limit) {
    int rank = 0, count = 0, ids[4];
    for (int j = 0; j < n; ++j) {
        if (slots[j] != slots[i])
            continue;
        if (j < i)
            ++rank;
        else if (count < limit)
            ids[count++] = j;
    }
    if (rank % limit)
        return -1;
    if (count == 1)
        return i;
    if (count == 2)
        return ids[1];
    return ids[1] | (ids[2] << 8) | (ids[count - 1] << 16);
}

static void measureGates(int b, int offset, int profile) {
    if (b == 2)
        return;
    auto snapshot = std::make_unique<GateRows>();
    int triples = 0;
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int l = 0; l < 40; ++l) {
        require(weights[l].gate && weights[l].down, "missing layer");
        CHECK(cudaMemcpy(snapshot.get(), recorded + l, sizeof(GateRows), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 8 * b; ++i) {
            int original = descriptor(snapshot->slots, b * 8, i, b < 4 ? 2 : 4);
            require(original == snapshot->peers[i], "original peer mismatch");
            int full = descriptor(snapshot->slots, b * 8, i, 4);
            snapshot->grouped[i] = full;
            triples += full >= 256 && ((full >> 8) & 255) == (full >> 16);
        }
        CHECK(cudaMemcpy(recorded[l].grouped, snapshot->grouped, b * 8 * 4, cudaMemcpyHostToDevice));
    }
    const int arms = b == 3 ? 6 : 2;
    cudaGraphExec_t exec[6] = {};
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int a = 0; a < arms; ++a) {
        cudaGraph_t graph;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < 40; ++l) {
            if (b > 3) {
                if (a)
                    products<2, true>(l, b, true, s);
                else
                    products<0, true>(l, b, false, s);
            } else {
                switch (a) {
                case 0:
                    products<0, false>(l, b, false, s);
                    break;
                case 1:
                    products<0, false>(l, b, true, s);
                    break;
                case 2:
                    products<1, false>(l, b, true, s);
                    break;
                case 3:
                    products<0, true>(l, b, false, s);
                    break;
                case 4:
                    products<0, true>(l, b, true, s);
                    break;
                case 5:
                    products<1, true>(l, b, true, s);
                    break;
                }
            }
        }
        CHECK(cudaStreamEndCapture(s, &graph));
        CHECK(cudaGraphInstantiate(&exec[a], graph, 0));
        CHECK(cudaGraphDestroy(graph));
        for (int l = 0; l < 40; ++l) {
            CHECK(cudaMemsetAsync(recorded[l].mid, 0xff, b * 9216 * 4, s));
            CHECK(cudaMemsetAsync(recorded[l].result, 0xff, b * 18432 * 4, s));
        }
        CHECK(cudaGraphLaunch(exec[a], s));
        CHECK(cudaStreamSynchronize(s));
        for (int l = 0; l < 40; ++l) {
            CHECK(cudaMemcpy(snapshot.get(), recorded + l, sizeof(GateRows), cudaMemcpyDeviceToHost));
            require(!memcmp(snapshot->result, snapshot->expected, b * 18432 * 4),
                    "routed or shared output mismatch");
        }
    }
    if (profile >= 0) {
        CHECK(cudaProfilerStart());
        CHECK(cudaGraphLaunch(exec[1], s));
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaProfilerStop());
    } else {
        for (int pass = 0; pass < 12; ++pass)
            for (int i = 0; i < arms; ++i) {
                const int a = pass % 2 ? arms - 1 - i : i;
                CHECK(cudaEventRecord(start, s));
                for (int rep = 0; rep < 3; ++rep)
                    CHECK(cudaGraphLaunch(exec[a], s));
                CHECK(cudaEventRecord(stop, s));
                CHECK(cudaEventSynchronize(stop));
                float ms;
                CHECK(cudaEventElapsedTime(&ms, start, stop));
                printf("triple offset=%d width=%d count=%d arm=%d pass=%d exact=%d ms=%.6f\n", offset, b,
                       triples, a, pass, b * 18432 * 40, ms / 3);
            }
    }
    fflush(stdout);
    for (int a = 0; a < arms; ++a)
        CHECK(cudaGraphExecDestroy(exec[a]));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaStreamDestroy(s));
}
#define Q4_TILE_BENCH
#include "block.cu"
