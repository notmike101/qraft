// Compare all 257 FP32 router rows using the actual 40-layer weights.
// No sampled answers, expert priors or captured routes enter this test.
#include "../src/qsa.cuh"
#include "../src/kvfifo.cuh"
#include "../src/grouped.cuh"
#include "../src/decode.cuh"
#include "../src/route_panel.cuh"
#include <cuda_profiler_api.h>
#include <random>

static constexpr int arms = 20, layers = 40, cols = 2048, rows = 257;
static constexpr int elements = layers * rows * 8;

static void launch(int arm, cudaStream_t s, B gate, B shared, C x, F y, F sg, int b) {
#define TRY(A, W, T, U, I, F)                                                                                  \
    case A:                                                                                                    \
        routeGrid<W, T, U, I, F>(s, gate, shared, x, y, sg, b);                                                \
        break
    switch (arm) {
    case 0:
        routerDot<<<dim3(129, b), 64, 0, s>>>(gate, shared, x, y, sg);
        break;
        TRY(1, 64, 1, 16, false, 0);
        TRY(2, 64, 1, 32, false, 0);
        TRY(3, 64, 1, 64, false, 0);
        TRY(4, 64, 1, 16, true, 0);
        TRY(5, 64, 1, 32, true, 0);
        TRY(6, 64, 1, 64, true, 0);
        TRY(7, 32, 1, 16, true, 0);
        TRY(8, 32, 1, 32, true, 0);
        TRY(9, 32, 1, 64, true, 0);
        TRY(10, 64, 2, 8, true, 0);
        TRY(11, 64, 2, 16, true, 0);
        TRY(12, 64, 2, 32, true, 0);
        TRY(13, 64, 2, 64, true, 0);
        TRY(14, 64, 2, 32, true, 1);
        TRY(15, 32, 2, 16, true, 0);
        TRY(16, 32, 2, 32, true, 0);
        TRY(17, 64, 4, 8, true, 1);
        TRY(18, 64, 4, 16, true, 1);
        TRY(19, 64, 4, 32, true, 1);
    default:
        throw std::runtime_error("unknown router panel");
    }
#undef TRY
}

int main(int argc, char **argv) try {
    size_t available, total;
    CHECK(cudaMemGetInfo(&available, &total));
    require(available > 20ull * 1024 * 1024 * 1024, "GPU busy");
    int profile = argc == 2 ? std::stoi(argv[1]) : 0;
    require(argc <= 2 && profile >= 0 && profile < arms, "invalid profile arm");
    Weights model("C:/models/Qwen4-35B-A3B");
    float *weights, *input, *output;
    CHECK(cudaMalloc(&weights, size_t(layers) * cols * rows * 4));
    CHECK(cudaMalloc(&input, layers * cols * 8 * 4));
    CHECK(cudaMalloc(&output, elements * 4));
    for (int l = 0; l < layers; l++) {
        auto base = "blk." + std::to_string(l) + ".ffn_gate_inp";
        for (int j : {0, 1}) {
            const auto &m = model.a.tensors.at(base + (j ? "_shexp.weight" : ".weight"));
            require(m.type == F32 && m.bytes == size_t(j ? 1 : 256) * cols * 4, "router matrix shape");
            CHECK(cudaMemcpy(weights + (l * rows + j * 256) * cols, m.host, m.bytes, cudaMemcpyHostToDevice));
        }
    }
    std::mt19937 rng(431);
    vector<float> x(layers * cols * 8), ref(elements), got(elements);
    for (auto &v : x)
        v = (int(rng() % 7939) - 3969) / 2017.f;
    CHECK(cudaMemcpy(input, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    puts("batch,pass,arm,us");
    for (int b : {1, 2, 3, 4, 6, 8}) {
        if (profile && b != 8)
            continue;
        cudaGraphExec_t exec[arms] = {};
        for (int a = 0; a < arms; a++) {
            if (profile && a != 0 && a != profile)
                continue;
            cudaGraph_t graph;
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < layers; l++) {
                auto w = weights + l * rows * cols;
                auto y = output + l * rows * 8;
                launch(a, s, (B)w, (B)(w + 256 * cols), input + l * 8 * cols, y, y + 256 * 8, b);
            }
            CHECK(cudaStreamEndCapture(s, &graph));
            CHECK(cudaGraphInstantiate(&exec[a], graph, 0));
            CHECK(cudaGraphDestroy(graph));
            CHECK(cudaMemsetAsync(output, 255, elements * 4, s));
            CHECK(cudaGraphLaunch(exec[a], s));
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(got.data(), output, got.size() * 4, cudaMemcpyDeviceToHost));
            if (a == 0)
                ref = got;
            else
                require(!memcmp(ref.data(), got.data(), got.size() * 4), "router mismatch");
        }
        if (profile) {
            CHECK(cudaProfilerStart());
            CHECK(cudaGraphLaunch(exec[0], s));
            CHECK(cudaGraphLaunch(exec[profile], s));
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaProfilerStop());
        } else {
            for (int p = 0; p < 10; p++)
                for (int i = 0; i < arms; i++) {
                    int a = p % 2 ? arms - 1 - i : i;
                    CHECK(cudaEventRecord(start, s));
                    for (int rep = 0; rep < 10; rep++)
                        CHECK(cudaGraphLaunch(exec[a], s));
                    CHECK(cudaEventRecord(stop, s));
                    CHECK(cudaEventSynchronize(stop));
                    float ms;
                    CHECK(cudaEventElapsedTime(&ms, start, stop));
                    printf("%d,%d,%d,%.5f\n", b, p, a, 1000 * ms / (10 * layers));
                }
        }
        for (auto g : exec)
            if (g)
                CHECK(cudaGraphExecDestroy(g));
        fflush(stdout);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaStreamDestroy(s));
    CHECK(cudaFree(output));
    CHECK(cudaFree(input));
    CHECK(cudaFree(weights));
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
