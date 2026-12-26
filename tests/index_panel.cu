#include "../src/index_panel.cuh"
#include <cuda_profiler_api.h>
#include <random>

struct Probe {
    Input *in;
    float *query, *scores;
    Cache c{};
    BlockFilter *filter;
    static constexpr int stride = 65536;
    cudaStream_t s;
    Probe() {
        CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CHECK(cudaMalloc(&in, 256 * sizeof(Input)));
        CHECK(cudaMalloc(&query, 256 * 512 * 4));
        CHECK(cudaMalloc(&scores, 256 * stride * 4));
        CHECK(cudaMalloc(&c.index, stride * 128 * 2));
        CHECK(cudaMalloc(&filter, sizeof(BlockFilter)));
        vector<half> keys(stride * 128);
        vector<float> q(256 * 512);
        std::mt19937 rng(4217);
        for (auto &v : keys)
            v = (int(rng() % 1731) - 865) / 991.f;
        for (auto &v : q)
            v = (int(rng() % 6311) - 3155) / 2419.f;
        CHECK(cudaMemcpy(c.index, keys.data(), keys.size() * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(query, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    }
    ~Probe() {
        cudaFree(in);
        cudaFree(query);
        cudaFree(scores);
        cudaFree(c.index);
        cudaFree(filter);
        cudaStreamDestroy(s);
    }
    void run(int b, int arm, int grid) {
        auto clear = b == 1 ? filter : nullptr;
        switch (arm) {
        case 0:
            if (b == 1)
                scoreGroups<16, 1, true><<<1024, 128, 0, s>>>(in, query, c, scores, stride, b, filter);
            else if (b <= 8)
                scoreGroups<16, 2><<<dim3(1024, (b + 1) / 2), 128, 0, s>>>(in, query, c, scores, stride, b);
            else
                scoreGroups<8, 2><<<dim3(64, (b + 1) / 2), 128, 0, s>>>(in, query, c, scores, stride, b);
            break;
#define TRY(A, W, K, T, M)                                                                                     \
    case A:                                                                                                    \
        indexPanel<W, K, T, M>                                                                                 \
            <<<dim3(grid, (b + T - 1) / T), 128, 0, s>>>(in, query, c, scores, stride, b, clear);              \
        break
            TRY(1, 32, 4, 1, 0);
            TRY(2, 32, 4, 1, 1);
            TRY(3, 32, 8, 1, 0);
            TRY(4, 32, 8, 1, 1);
            TRY(5, 16, 2, 1, 0);
            TRY(6, 16, 2, 1, 1);
            TRY(7, 16, 4, 1, 0);
            TRY(8, 16, 4, 1, 1);
            TRY(9, 8, 2, 1, 0);
            TRY(10, 8, 2, 1, 1);
            TRY(11, 16, 2, 1, 2);
            TRY(12, 32, 2, 2, 0);
            TRY(13, 32, 2, 2, 1);
            TRY(14, 32, 4, 2, 0);
            TRY(15, 32, 4, 2, 1);
            TRY(16, 16, 1, 2, 0);
            TRY(17, 16, 1, 2, 1);
            TRY(18, 16, 2, 2, 0);
            TRY(19, 16, 2, 2, 1);
            TRY(20, 8, 1, 2, 0);
            TRY(21, 8, 1, 2, 1);
            TRY(22, 16, 2, 2, 2);
            TRY(23, 32, 2, 4, 0);
            TRY(24, 32, 2, 4, 1);
            TRY(25, 16, 1, 4, 0);
            TRY(26, 16, 1, 4, 1);
#undef TRY
#define STRIP(A, W, K, T, M, S)                                                                                \
    case A:                                                                                                    \
        indexPanel<W, K, T, M, S>                                                                              \
            <<<dim3(grid, (b + T - 1) / T), 128, 0, s>>>(in, query, c, scores, stride, b, clear);              \
        break
            STRIP(27, 16, 4, 1, 0, 8);
            STRIP(28, 32, 4, 2, 0, 8);
            STRIP(29, 32, 4, 2, 1, 8);
            STRIP(30, 16, 2, 2, 0, 8);
            STRIP(31, 16, 2, 2, 1, 8);
            STRIP(32, 32, 2, 4, 0, 8);
            STRIP(33, 32, 2, 4, 1, 8);
            STRIP(34, 32, 4, 2, 1, 1);
            STRIP(35, 16, 2, 2, 0, 1);
            STRIP(36, 32, 2, 4, 0, 1);
#undef STRIP
        default:
            throw std::runtime_error("invalid arm");
        }
    }
    void test(int b, int pos, int grid, int passes, int profile) {
        require(b >= 1 && b <= 256 && pos >= 0 && pos <= 4 * stride - b, "input range");
        require(grid >= 8 && grid <= 65536 && grid % 8 == 0, "grid must be a multiple of eight");
        require(profile >= 0 && profile < (b == 1 ? 12 : 37), "invalid profile arm");
        vector<Input> rows(b);
        for (int i = 0; i < b; i++)
            rows[i].pos = pos + i;
        CHECK(cudaMemcpy(in, rows.data(), b * sizeof(Input), cudaMemcpyHostToDevice));
        const int bytes = b * stride * 4;
        vector<float> gold(b * stride), data(b * stride);
        int n = b == 1 ? 12 : 37;
        int reps = b > 8 ? 2 : 40;
        vector<cudaGraphExec_t> exec(n);
        vector<int> arms;
        if (passes && grid != 1024 && grid != 256 && b > 1)
            arms = {0, 7, 14, 15, 18, 19, 23, 24, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};
        else
            for (int i = 0; i < n; i++)
                arms.push_back(i);
        for (int a : arms) {
            CHECK(cudaMemset(scores, 0xcd, bytes));
            CHECK(cudaMemset(filter, 127, sizeof(BlockFilter)));
            run(b, a, grid);
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(data.data(), scores, bytes, cudaMemcpyDeviceToHost));
            if (!a)
                gold = data;
            else
                require(!memcmp(gold.data(), data.data(), bytes), "score mismatch");
            if (b == 1) {
                BlockFilter f;
                CHECK(cudaMemcpy(&f, filter, sizeof(f), cudaMemcpyDeviceToHost));
                for (int v : f.bins)
                    require(!v, "uncleared bin");
            }
            if (!passes)
                continue;
            cudaGraph_t graph;
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < reps; i++)
                run(b, a, grid);
            CHECK(cudaStreamEndCapture(s, &graph));
            CHECK(cudaGraphInstantiate(&exec[a], graph, 0));
            CHECK(cudaGraphDestroy(graph));
            CHECK(cudaGraphLaunch(exec[a], s));
            CHECK(cudaStreamSynchronize(s));
        }
        if (profile) {
            CHECK(cudaProfilerStart());
            for (int a : {0, profile})
                run(b, a, grid);
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaProfilerStop());
        }
        if (!passes)
            return;
        cudaEvent_t begin, end;
        CHECK(cudaEventCreate(&begin));
        CHECK(cudaEventCreate(&end));
        for (int pass = 0; pass < passes; pass++) {
            for (size_t i = 0; i < arms.size(); i++) {
                int a = arms[(pass & 1) ? arms.size() - 1 - i : i];
                CHECK(cudaEventRecord(begin, s));
                CHECK(cudaGraphLaunch(exec[a], s));
                CHECK(cudaEventRecord(end, s));
                CHECK(cudaEventSynchronize(end));
                float ms;
                CHECK(cudaEventElapsedTime(&ms, begin, end));
                printf("%d,%d,%d,%d,%d,%.5f\n", b, pos, grid, pass, a, ms * 1000 / reps);
            }
            fflush(stdout);
        }
        CHECK(cudaEventDestroy(begin));
        CHECK(cudaEventDestroy(end));
        for (auto e : exec)
            if (e)
                CHECK(cudaGraphExecDestroy(e));
    }
};

int main(int argc, char **argv) try {
    require(argc == 1 || argc == 5 || (argc == 2 && string(argv[1]) == "--context"),
            "usage: index_panel [--context | batch position grid arm]");
    Probe probe;
    if (argc == 5)
        probe.test(std::stoi(argv[1]), std::stoi(argv[2]), std::stoi(argv[3]), 0, std::stoi(argv[4]));
    else if (argc == 2 && string(argv[1]) == "--context") {
        puts("batch,position,grid,pass,arm,us");
        for (int p : {32768, 75000, 150000, 198000, 252000})
            for (int b : {2, 3, 4, 6, 8, 256})
                for (int g : b > 8 ? vector<int>{8, 16, 32} : vector<int>{128, 512})
                    probe.test(b, p, g, 6, 0);
    } else {
        for (auto b : {1, 2, 3, 4, 6, 8, 15, 240, 256})
            for (int p : {2047, 2051, 262144 - b})
                probe.test(b, p, 128, 0, 0);
        puts("batch,position,grid,pass,arm,us");
        for (int b : {1, 2, 3, 4, 6, 8, 256})
            for (int g : b > 8 ? vector<int>{8, 16, 32, 64} : vector<int>{128, 256, 512, 1024})
                probe.test(b, 150000, g, 6, 0);
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
