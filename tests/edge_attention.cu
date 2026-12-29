// Compare the complete production attention paths, including partial
// groups, the dense prefix, guard words and all four output layouts.
#include "../src/engine.cuh"
#include <random>
#include <numeric>
#include <cuda_profiler_api.h>

namespace {
constexpr int cap = 262144, maxTestBatch = 256, chunks = 33, fence = 32;
struct Inputs {
    Input *positions;
    int *ids;
    Cache c;
    F q, partial, output;
};

__global__ void fillKV(half *data) {
    unsigned j = 256 * blockIdx.x + threadIdx.x;
    unsigned v = j * 1664525u + 1013904223u;
    v = (v ^ (v >> 15)) * 22695477u + 1;
    data[j] = __float2half(float(int(v >> 16) - 32768) / 16384);
}

template <bool Eight> void split(Inputs a, int batch) {
    if constexpr (Eight)
#ifdef QRAFT_EDGE_BOUNDED
        value_quads::boundedValues<<<dim3(9,4,batch),256>>>(a.positions,a.q,a.c,a.ids,a.partial);
#elif defined(QRAFT_EDGE_QUADS)
        value_quads::launch<0>(a.positions,a.q,a.c,a.ids,a.partial,batch);
#elif defined(QRAFT_EDGE_PAIRS)
        value_pairs::launch<0>(a.positions,a.q,a.c,a.ids,a.partial,batch);
#else
        attendTile<8, false, 4, 4>
            <<<dim3(chunks, 2, batch), 256>>>(a.positions, a.q, a.c, a.ids, a.partial, chunks);
#endif
    else
        attendTile<4, false, 16, 1>
            <<<dim3(chunks, 4, batch), 256>>>(a.positions, a.q, a.c, a.ids, a.partial, chunks);
}

void check(Inputs a, int seed, int first, int batch, bool profile) {
    std::mt19937 rng(seed + first + batch);
    vector<int> list(batch * 512, -1), rows((first + batch - 1) / 4);
    std::iota(rows.begin(), rows.end(), 0);
    vector<Input> positions(batch);
    vector<float> q(batch * 8192);
    int valid = 0;
    for (int t = 0; t < batch; ++t) {
        int n = first + t;
        positions[t].pos = n - 1;
        int end = std::min(512, n / 4) * 4 + n % 4;
        valid += (end + 63) / 64;
        if (n / 4 > 512) {
            std::shuffle(rows.begin(), rows.begin() + n / 4, rng);
            std::sort(rows.begin(), rows.begin() + 512);
            std::copy_n(rows.begin(), 512, list.begin() + t * 512);
        }
    }
    for (auto &x : q)
        x = (int(rng() % 16385) - 8192) / 3921.f;
    CHECK(cudaMemcpy(a.q, q.data(), 4 * q.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(a.ids, list.data(), 4 * list.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(a.positions, positions.data(), batch * sizeof(Input), cudaMemcpyHostToDevice));
    int partial = batch * 16 * chunks * 258, output = batch * 4096;
    vector<float> parts(partial + fence), ref(parts.size());
    vector<float> result(output + fence), gold[4];
    for (int arm = 0; arm < 2; ++arm) {
        CHECK(cudaMemset(a.partial, 255, parts.size() * 4));
        if (arm)
            split<true>(a, batch);
        else
            split<false>(a, batch);
        CHECK(cudaMemcpy(parts.data(), a.partial, parts.size() * 4, cudaMemcpyDeviceToHost));
        if (!arm) {
            int finite = 0;
            for (int i = 0; i < partial; ++i)
                finite += int(std::isfinite(parts[i]));
            require(finite == valid * 16 * 258, "sparse partial count");
            for (int i = partial; i < partial + fence; ++i)
                require(std::isnan(parts[i]), "partial guard");
            ref = parts;
        } else
            require(!memcmp(parts.data(), ref.data(), parts.size() * 4), "sparse partial mismatch");
        for (int mode = 0; mode < 4; ++mode) {
            CHECK(cudaMemset(a.output, 255, result.size() * 4));
#define COMBINE(K, P, R)                                                                                       \
    case K:                                                                                                    \
        combine<P, R><<<dim3(16, batch), 256>>>(a.positions, a.q, a.partial, chunks, a.output);                \
        break
            switch (mode) {
                COMBINE(0, false, false);
                COMBINE(1, true, false);
                COMBINE(2, false, true);
                COMBINE(3, true, true);
            }
#undef COMBINE
            CHECK(cudaMemcpy(result.data(), a.output, result.size() * 4, cudaMemcpyDeviceToHost));
            if (!arm) {
                for (int i = 0; i < output; ++i)
                    require(std::isfinite(result[i]), "invalid attention result");
                for (int i = output; i < output + fence; ++i)
                    require(std::isnan(result[i]), "output guard");
                gold[mode] = result;
            } else
                require(!memcmp(result.data(), gold[mode].data(), result.size() * 4),
                        "combined output mismatch");
        }
    }
    if (profile) {
        CHECK(cudaProfilerStart());
        split<false>(a, batch);
        split<true>(a, batch);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
    }
    printf("%d,%d,%d,%d,%d\n", seed, first, batch, valid * 16 * 258, 4 * output);
    fflush(stdout);
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 2 || argc == 3, "usage: edge_attention seed [profile_batch|--boundaries]");
    int seed = std::stoi(argv[1]);
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free >= 23000 * MiB, "GPU busy");
    Arena arena;
    arena.alloc(704 * MiB);
    Inputs a{};
    a.c.kv = arena.get<half>(cap * 1024);
    a.positions = arena.get<Input>(maxTestBatch);
    a.q = arena.get<float>(maxTestBatch * 8192);
    a.ids = arena.get<int>(maxTestBatch * 512);
    a.partial = arena.get<float>(maxTestBatch * 16 * chunks * 258 + fence);
    a.output = arena.get<float>(maxTestBatch * 4096 + fence);
    fillKV<<<cap * 4, 256>>>(a.c.kv);
    puts("seed,first,batch,partial_floats,output_floats");
    if (argc == 3 && std::string(argv[2]) == "--boundaries") {
        check(a, seed, 2051, 3, false);
        check(a, seed, cap - 3, 4, false);
    } else if (argc == 3) {
        int batch = std::stoi(argv[2]);
        require(batch > 0 && batch <= maxTestBatch, "bad profile batch");
        check(a, seed, 192574 - batch + 1, batch, true);
    } else {
        for (int first = 1; first <= 2049; first += 256)
            check(a, seed, first, 256, false);
        for (int end : {2053, 150000, 192574, 251669, 262144})
            for (int batch : {1, 2, 3, 4, 6, 8, 240, 256})
                check(a, seed, end - batch + 1, batch, false);
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
