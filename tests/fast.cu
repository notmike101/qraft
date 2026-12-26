#include "../src/engine.cuh"
#include <random>
#include <numeric>
#include <cmath>
#include <cuda_profiler_api.h>
template <class Fn> void timeKernel(const char *label, int n, Fn fn) {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    fn();
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < n; i++)
        fn();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    printf("%s reps=%d us=%.4f\n", label, n, ms * 1000.f / n);
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
}
void matrices(Weights &w, bool profile, bool stripes = false) {
    for (string key : {"blk.0.attn_qkv_gate.weight", "blk.0.hc_attn_up.weight",
                       "blk.0.hc_ffn_down_inject.weight", "blk.0.ssm_out.weight"}) {
        auto t = w.a.tensors.at(key);
        int n = t.cols, m = t.rows, pitch = n == 256 ? 260 : n;
        require(t.type == Q8 && m % 4 == 0, "Q8 shape");
        Arena a;
        a.alloc(160 * MiB);
        auto weights = a.get<Byte>(t.bytes), pack = a.get<Byte>(t.bytes);
        t.gpu = weights;
        CHECK(cudaMemcpy(weights, t.host, t.bytes, cudaMemcpyHostToDevice));
        packQ8<<<(n * m / 128 + 7) / 8, 256>>>(weights, pack, n * m / 128);
        F x = a.get<float>(512 * pitch), y = a.get<float>(512 * m);
        float4 *layout = a.get<float4>(512 * n / 4);
        vector<float> input(512 * pitch);
        std::mt19937 rng(515);
        for (auto &v : input)
            v = float(int(rng() % 45677) - 22977) / 13777.f;
        CHECK(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
        for (int batch : {1, 19, 256, 512}) {
            printf("%s n=%d m=%d b=%d\n", key.c_str(), n, m, batch);
            vector<float> gold(m * batch), out(m * batch);
            int reps = batch == 1 ? 100 : batch == 19 ? 3 : 4;
            prefill.reuse = false;
            timeKernel("gemv", reps, [&] { linear(nullptr, t, x, y, batch, nullptr, false, pitch); });
            CHECK(cudaMemcpy(gold.data(), y, gold.size() * 4, cudaMemcpyDeviceToHost));
            auto check = [&] {
                CHECK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
                require(!memcmp(gold.data(), out.data(), out.size() * 4), "projection mismatch");
            };
            if (batch == 1) {
                timeKernel("packed11", reps,
                           [&] { launchPacked<1, 1>(nullptr, pack, x, y, n, m, pitch, batch); });
                check();
                continue;
            }
            prefill.reuse = true;
            timeKernel("rowsQ8", reps, [&] { linear(nullptr, t, x, y, batch, nullptr, false, pitch); });
            check();
            auto test = [&](auto fn, const char *label) {
                timeKernel(label, reps, fn);
                check();
            };
            test([&] { launchMatrix<4, 4>(nullptr, weights, x, y, n, m, pitch, batch); }, "matrix44");
            test([&] { launchMatrix<2, 8>(nullptr, weights, x, y, n, m, pitch, batch); }, "matrix28");
            test([&] { launchMatrix<4, 8>(nullptr, weights, x, y, n, m, pitch, batch); }, "matrix48");
            test([&] { launchPacked<4, 4>(nullptr, pack, x, y, n, m, pitch, batch); }, "packed44");
            test([&] { launchPacked<2, 8>(nullptr, pack, x, y, n, m, pitch, batch); }, "packed28");
            test([&] { launchPacked<4, 8>(nullptr, pack, x, y, n, m, pitch, batch); }, "packed48");
            test([&] { launchPacked<4, 8, true>(nullptr, pack, x, y, n, m, pitch, batch); }, "scatter4x8");
            if (batch >= 256) {
                test([&] { launchPacked<4, 12>(nullptr, pack, x, y, n, m, pitch, batch); }, "packed4x12");
                test([&] { launchPacked<4, 16>(nullptr, pack, x, y, n, m, pitch, batch); }, "packed4x16");
                if (m % 8 == 0) {
                    test([&] { launchPacked<8, 4>(nullptr, pack, x, y, n, m, pitch, batch); }, "packed8x4");
                    test([&] { launchPacked<8, 8>(nullptr, pack, x, y, n, m, pitch, batch); }, "packed8x8");
                    test([&] { launchPacked<8, 8, true>(nullptr, pack, x, y, n, m, pitch, batch); },
                         "scatter8x8");
#define INPUT(V, U, S)                                                                                         \
    test(                                                                                                      \
        [&] {                                                                                                  \
            if (V)                                                                                             \
                packInputs<<<dim3((n + 511) / 512, batch), 128>>>(x, layout, n, pitch);                        \
            packedMatrix<8, 8, true, V, U, S>                                                                  \
                <<<dim3(m / 32, batch / 8), 128>>>(pack, V ? (C)layout : x, y, n, m, pitch, batch);            \
        },                                                                                                     \
        "layout" #V "u" #U "stripe" #S)
                    INPUT(true, 2, 0);
                    INPUT(true, 1, 0);
                    INPUT(false, 1, 0);
                    INPUT(false, 2, 16);
                    INPUT(true, 2, 16);
                    INPUT(true, 1, 16);
                    INPUT(false, 1, 16);
                    INPUT(true, 1, 4);
                    INPUT(true, 2, 4);
                    INPUT(false, 2, 4);
                    INPUT(true, 2, 0);
#undef INPUT
                    test([&] { launchPacked<8, 8>(nullptr, pack, x, y, n, m, pitch, batch); }, "repeat8x8");
                    test([&] { launchPacked<8, 8, true>(nullptr, pack, x, y, n, m, pitch, batch); },
                         "scatter8x8");
                }
                test([&] { launchPacked<4, 8>(nullptr, pack, x, y, n, m, pitch, batch); }, "packed4x8");
            }
            if (stripes && m == 12288 && batch == 256) {
                CHECK(cudaProfilerStart());
                packedMatrix<8, 8, true><<<dim3(m / 32, batch / 8), 128>>>(pack, x, y, n, m, pitch, batch);
                packedMatrix<8, 8, true, false, 2, 4>
                    <<<dim3(m / 32, batch / 8), 128>>>(pack, x, y, n, m, pitch, batch);
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaProfilerStop());
                check();
                return;
            }
            if (profile && m == 12288 && batch == 512) {
                CHECK(cudaProfilerStart());
                launchPacked<4, 8>(nullptr, pack, x, y, n, m, pitch, batch);
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaProfilerStop());
            }
        }
    }
}
template <int Type, int N> __global__ void bankCheck(B raw, B packed, C x, int *errors) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int stride = (N / 256) * (Type == Q4K ? 144 : Type == Q5K ? 176 : 210);
    float expected = dot<Type>(raw + row * stride, x, N);
    float got;
    if constexpr (Type == Q6K)
        got = packedDownQ6(packed, x, row);
    else
        got = directK<Type, N, true>(packed + row * stride, x);
    if (!(threadIdx.x & 31) && __float_as_uint(got) != __float_as_uint(expected))
        atomicAdd(errors, 1);
}
void checkBank(const Tensor &t, C x) {
    Arena mem;
    mem.alloc(2 * MiB);
    auto packed = mem.get<Byte>(t.bytes / 256);
    int *count = mem.get<int>(1);
    auto directory = mem.get<Directory>(1);
    CHECK(cudaMemset(directory, 0, sizeof(Directory)));
    CHECK(cudaMemset(count, 0, 4));
    Bank test{t.gpu, packed, int(t.bytes / 256), int(t.bytes / 256), 1};
    loadPackedBank<<<dim3(32, 1, 1), 128>>>(test, directory, true);
    if (t.type == Q4K && t.cols == 2048)
        bankCheck<Q4K, 2048><<<128, 128>>>(t.gpu, packed, x, count);
    else if (t.type == Q5K && t.cols == 2048)
        bankCheck<Q5K, 2048><<<128, 128>>>(t.gpu, packed, x, count);
    else if (t.type == Q5K && t.cols == 512)
        bankCheck<Q5K, 512><<<512, 128>>>(t.gpu, packed, x, count);
    else if (t.type == Q6K && t.cols == 512)
        bankCheck<Q6K, 512><<<512, 128>>>(t.gpu, packed, x, count);
    else
        require(false, "unexpected expert type");
    int errors;
    CHECK(cudaMemcpy(&errors, count, 4, cudaMemcpyDeviceToHost));
    require(!errors, "expert cache layout mismatch");
    printf("bitwise packed bank type=%d rows=%d\n", int(t.type), int(t.rows));
}
// Validate the two-ended schedule even at the tightest grid bound.
// Counts here are intentionally adversarial and independent of the prompt.
void splitScheduleTest() {
    Arena mem;
    mem.alloc(MiB);
    auto g = mem.get<Groups>(1);
    auto host = std::make_unique<Groups>();
    for (int b : {64, 65, 160, 255, 256, 511, 512}) {
        for (int mode = 0; mode < 3; mode++) {
            std::fill_n(host->count, 256, 0);
            for (int i = 0; i < 8 * b; i++) {
                int id = mode == 0   ? i % 8
                         : mode == 1 ? i % 256
                                     : (i < 1280 ? i % 256 : ((i - 1280) / 8) % 256);
                host->count[id]++;
            }
            CHECK(cudaMemcpy(g, host.get(), sizeof(*g), cudaMemcpyHostToDevice));
            scheduleTails<<<1, 256>>>(g);
            CHECK(cudaMemcpy(host.get(), g, sizeof(*g), cudaMemcpyDeviceToHost));
            require(host->used <= b + 96 && host->shortCount <= 256 && host->used + host->shortCount <= 768,
                    "schedule size");
            vector<int> seen(256 * 512);
            for (int i = 0; i < 768; i++) {
                if (i >= host->used && i < 768 - host->shortCount)
                    continue;
                Tile tile = host->list[i];
                require(tile.size >= 1 && tile.size <= 8 && (tile.size > 4) == (i < host->used), "tile width");
                require(tile.expert >= 0 && tile.expert < 256 && tile.offset >= 0 &&
                            tile.offset + tile.size <= host->count[tile.expert],
                        "route bounds");
                for (int j = 0; j < tile.size; j++)
                    require(!seen[tile.expert * 512 + tile.offset + j]++, "duplicate route");
            }
            require(std::accumulate(seen.begin(), seen.end(), 0) == 8 * b, "missing route");
        }
    }
}
void experts(Weights &w) {
    Arena a;
    a.alloc(360 * MiB);
    auto data = a.get<Byte>(210 * MiB);
    auto g = a.get<Groups>(1);
    F x = a.get<float>(512 * 4096), y = a.get<float>(512 * 16384);
    vector<float> values(512 * 4096);
    std::mt19937 rng(78);
    for (auto &v : values)
        v = float(int(rng() % 11093) - 5500) / 4077.f;
    CHECK(cudaMemcpy(x, values.data(), values.size() * 4, cudaMemcpyHostToDevice));
    int *ids = a.get<int>(4096);
    int chosen[4096];
    for (int i = 0; i < 512; i++) {
        int e = rng() % 256;
        for (int j = 0; j < 8; j++)
            chosen[i * 8 + j] = (e + 13 * j) % 256;
    }
    CHECK(cudaMemcpy(ids, chosen, sizeof(chosen), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(g, 0, sizeof(Groups)));
    distribute<<<16, 256>>>(g, ids, 4096);
    schedule<<<1, 256>>>(g);
    for (string name : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.25.ffn_up_exps.weight",
                        "blk.25.ffn_down_exps.weight"}) {
        Tensor t = w.a.tensors.at(name);
        t.gpu = data;
        CHECK(cudaMemcpy(data, t.host, t.bytes, cudaMemcpyHostToDevice));
        printf("%s\n", name.c_str());
        checkBank(t, x);
        vector<float> gold(t.rows * 4096), out(t.rows * 4096);
        auto op = [&] { launchGrouped(nullptr, g, t, x, y, 512, t.cols == 512); };
        prefill.expertMatrix = false;
        timeKernel("group", 5, op);
        CHECK(cudaMemcpy(gold.data(), y, gold.size() * 4, cudaMemcpyDeviceToHost));
        prefill.expertMatrix = true;
        CHECK(cudaMemset(y, 0, out.size() * 4));
        timeKernel("matrixExpert", 5, op);
        CHECK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
        require(!memcmp(gold.data(), out.data(), out.size() * 4), "expert mismatch");
        auto compare = [&](auto fn, const char *label) {
            CHECK(cudaMemset(y, 0, out.size() * 4));
            timeKernel(label, 10, fn);
            CHECK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
            require(!memcmp(gold.data(), out.data(), out.size() * 4), "matrix header");
        };
#define CHECK_TILE(T, R, H)                                                                                    \
    if (t.type == T)                                                                                           \
    compare(                                                                                                   \
        [&] {                                                                                                  \
            matrixExpert<T, R, H><<<dim3(t.rows / (4 * R), 768), 128>>>(                                       \
                g, t.gpu, x, y, t.cols, t.rows, int(rowBytes(t.type, t.cols)), t.cols == 512);                 \
        },                                                                                                     \
        "rows" #R " header" #H)
        CHECK_TILE(Q4K, 2, true);
        CHECK_TILE(Q4K, 4, true);
        CHECK_TILE(Q4K, 4, false);
        CHECK_TILE(Q5K, 2, true);
        CHECK_TILE(Q5K, 4, true);
        CHECK_TILE(Q5K, 4, false);
        CHECK_TILE(Q6K, 4, false);
        scheduleTails<<<1, 256>>>(g);
        prefill.splitTiles = true;
        CHECK(cudaMemset(y, 0xff, out.size() * 4));
        op();
        CHECK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
        require(!memcmp(gold.data(), out.data(), out.size() * 4), "split tile mismatch");
        prefill.splitTiles = false;
        schedule<<<1, 256>>>(g);
    }
}
void headTest(Weights &w) {
    auto t = w.a.tensors.at("output.weight");
    require(t.type == Q6K && t.bytes == size_t(248320) * 1680, "Q6_K head");
    Arena a;
    a.alloc(850 * MiB);
    Byte *raw = a.get<Byte>(t.bytes), *packed = a.get<Byte>(t.bytes);
    t.gpu = raw;
    CHECK(cudaMemcpy(raw, t.host, t.bytes, cudaMemcpyHostToDevice));
    packHead<<<248320, 256>>>(raw, packed);
    F x = a.get<float>(8 * 2048), y = a.get<float>(8 * 248320);
    vector<float> input(8 * 2048), gold(8 * 248320), out(8 * 248320);
    std::mt19937 rng(479);
    for (auto &v : input)
        v = float(int(rng() % 65535) - 32768) / 7012.f;
    CHECK(cudaMemcpy(x, input.data(), 8192, cudaMemcpyHostToDevice));
    timeKernel("head", 60, [&] { linear(nullptr, t, x, y, 1); });
    CHECK(cudaMemcpy(gold.data(), y, 248320 * 4, cudaMemcpyDeviceToHost));
    auto check = [&]() {
        CHECK(cudaMemcpy(out.data(), y, 248320 * 4, cudaMemcpyDeviceToHost));
        require(!memcmp(gold.data(), out.data(), 248320 * 4), "head mismatch");
    };
    timeKernel("head2", 60, [&] { packedHead<2><<<62080, 128>>>(packed, x, y); });
    check();
    timeKernel("head4", 60, [&] { packedHead<4><<<62080, 128>>>(packed, x, y); });
    check();
    timeKernel("head8", 60, [&] { packedHead<8><<<62080, 128>>>(packed, x, y); });
    check();
    CHECK(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
    for (int j = 0; j < 8; j++)
        linear(nullptr, t, x + 2048 * j, y + 248320 * j, 1);
    CHECK(cudaMemcpy(gold.data(), y, gold.size() * 4, cudaMemcpyDeviceToHost));
    auto layout = a.get<float4>(8 * 512);
    for (int b : {2, 4, 8}) {
        CHECK(cudaMemset(y, 0xff, out.size() * 4));
        printf("verify width=%d ", b);
        timeKernel("packed", 32, [&] {
            if (b == 2)
                packedHead<4, 2><<<62080, 128>>>(packed, x, y);
            if (b == 4)
                packedHead<2, 4><<<62080, 128>>>(packed, x, y);
            if (b == 8)
                packedHead<1, 8><<<62080, 128>>>(packed, x, y);
        });
        CHECK(cudaMemcpy(out.data(), y, b * 248320 * 4, cudaMemcpyDeviceToHost));
        require(!memcmp(gold.data(), out.data(), b * 248320 * 4), "batched head mismatch");
        CHECK(cudaMemset(y, 0xff, out.size() * 4));
        timeKernel("vector", 32, [&] {
            packInputs<<<dim3(4, b), 128>>>(x, layout, 2048, 2048);
            if (b == 2)
                packedHead<4, 2, true><<<62080, 128>>>(packed, (C)layout, y);
            if (b == 4)
                packedHead<2, 4, true><<<62080, 128>>>(packed, (C)layout, y);
            if (b == 8)
                packedHead<1, 8, true><<<62080, 128>>>(packed, (C)layout, y);
        });
        CHECK(cudaMemcpy(out.data(), y, b * 248320 * 4, cudaMemcpyDeviceToHost));
        require(!memcmp(gold.data(), out.data(), b * 248320 * 4), "vector head mismatch");
    }
}
void routerTest() {
    Arena a;
    a.alloc(MiB);
    F src = a.get<float>(256), w = a.get<float>(8);
    int *ids = a.get<int>(8);
    std::mt19937 rng(81);
    vector<float> input(256);
    for (int i = 0; i < 128; i++) {
        for (auto &x : input)
            x = i == 0 ? 0 : float(int(rng() % (i * 4)) - i * 2) / 13;
        CHECK(cudaMemcpy(src, input.data(), 1024, cudaMemcpyHostToDevice));
        float expected[8], actual[8];
        int selected[8], test[8];
        routerPick<<<1, 256>>>(src, ids, w);
        CHECK(cudaMemcpy(expected, w, 32, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(selected, ids, 32, cudaMemcpyDeviceToHost));
        warpRouter<<<1, 32>>>(src, ids, w);
        CHECK(cudaMemcpy(actual, w, 32, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(test, ids, 32, cudaMemcpyDeviceToHost));
        require(!memcmp(expected, actual, 32) && !memcmp(selected, test, 32), "router changed");
    }
    timeKernel("routerPick", 500, [&] { routerPick<<<1, 256>>>(src, ids, w); });
    timeKernel("warpRouter", 500, [&] { warpRouter<<<1, 32>>>(src, ids, w); });
}
template <bool Short = false> void poolTest() {
    Arena mem;
    mem.alloc(MiB);
    auto gpu = mem.get<Directory>(40);
    auto x = mem.get<float>(256), weights = mem.get<float>(8);
    auto slots = mem.get<int>(8);
    std::mt19937 rnd(34221);
    // Force evictions even for all-tied scores and wide cold starts.
    constexpr int capacity = 16;
    vector<Directory> table(40);
    auto group = [](int l) { return l < 16 ? 0 : l < 24 ? 16 : 24; };
    for (int l = 0; l < 40; l++)
        for (int i = 0; i < 256; i++)
            table[l].slot[i] = i >= 256 - capacity ? (l - group(l)) * capacity + i - 256 + capacity : -1;
    CHECK(cudaMemcpy(gpu, table.data(), 40 * sizeof(Directory), cudaMemcpyHostToDevice));
    int cold = 0, hits = 0;
    for (int t = 0; t < 400; t++) {
        int l = t % 40, lo = group(l), hi = lo == 0 ? 16 : lo == 16 ? 24 : 40;
        float v[256], ref[8], actual[8];
        int ids[8], result[8];
        for (int i = 0; i < 256; ++i)
            v[i] = t < 80 ? (i % 2 ? 0.f : -0.f) : (int(rnd() % 73) - 36) * .03125f;
        if (t >= 300 && t < 350)
            for (int i = 0; i < 256; i++)
                v[i] = i < 6 ? 1e12f : -float(i + 1);
        if (t >= 350)
            for (int i = 0; i < 256; i++)
                v[i] = std::nextafter(1.f + (i % 7) * 1.1920928955078125e-7f, 2.f);
        CHECK(cudaMemcpy(x, v, sizeof(v), cudaMemcpyHostToDevice));
        routerPick<<<1, 256>>>(x, slots, weights);
        CHECK(cudaMemcpy(ref, weights, 32, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(ids, slots, 32, cudaMemcpyDeviceToHost));
        int count = 0;
        for (int id : ids)
            count += table[l].slot[id] < 0;
        poolRoute<Short><<<1, 256>>>(x, slots, weights, gpu, l, .999f);
        CHECK(cudaMemcpy(actual, weights, 32, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(result, slots, 32, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(table.data(), gpu, 40 * sizeof(Directory), cudaMemcpyDeviceToHost));
        require(!memcmp(actual, ref, 32) && count == table[l].count, "router weights or misses");
        hits += count == 0;
        cold += count == 8;
        for (int k = 0; k < 8; k++)
            require(result[k] >= 0 && result[k] == table[l].slot[ids[k]], "missing routed expert");
        vector<int> used((hi - lo) * capacity);
        for (int j = lo; j < hi; j++)
            for (int id : table[j].slot)
                if (id >= 0)
                    require(id < int(used.size()) && !used[id]++, "duplicate slot");
        require(std::count(used.begin(), used.end(), 1) == int(used.size()), "lost slot");
        for (int j = 0; j < count; j++)
            require(std::find(ids, ids + 8, table[l].missing[j]) != ids + 8, "wrong fill identity");
    }
    timeKernel(Short ? "shortKeys" : "poolRoute", 1000,
               [&] { poolRoute<Short><<<1, 256>>>(x, slots, weights, gpu, 39, .999f); });
    require(cold && hits, "cache paths");
    printf("pool routes=400 cold=%d hits=%d matched reference weights, IDs and slot ownership\n", cold, hits);
}
void samplerPartitions() {
    Arena mem;
    mem.alloc(2 * MiB);
    F logits = mem.get<float>(248320);
    auto out = mem.get<MaxPair>(485 * 4);
    vector<float> values(248320);
    vector<MaxPair> list(485 * 4);
    std::mt19937 gen(17);
    for (int mode = 0; mode < 3; mode++) {
        for (auto &x : values)
            x = float(int(gen() % 100000) - 50000);
        for (int i = 0; i < 20; i++)
            values[mode == 1 ? 485 * i : i] = mode == 2 ? 60000.f : 60000.f - i;
        CHECK(cudaMemcpy(logits, values.data(), values.size() * 4, cudaMemcpyHostToDevice));
        candidates<512><<<485, 512>>>(logits, out);
        CHECK(cudaMemcpy(list.data(), out, list.size() * sizeof(MaxPair), cudaMemcpyDeviceToHost));
        float bound = -INFINITY;
        for (int i = 0; i < 485; i++) {
            int local[512];
            for (int j = 0; j < 512; j++)
                local[j] = i + 485 * j;
            std::partial_sort(local, local + 4, local + 512, [&](int a, int b) {
                return values[a] > values[b] || (values[a] == values[b] && a < b);
            });
            for (int j = 0; j < 4; j++) {
                auto r = list[4 * i + j];
                require(r.id == local[j] && r.value == values[local[j]], "shortlist candidate");
            }
            bound = std::max(bound, list[4 * i + 3].value);
        }
        std::partial_sort(list.begin(), list.begin() + 21, list.end(),
                          [](MaxPair a, MaxPair b) { return a.value > b.value; });
        bool valid = list[19].value > bound;
        for (int i = 0; i < 20; i++)
            valid = valid && list[i].value > list[i + 1].value;
        require(valid == (mode == 0), "shortlist fallback");
        if (valid)
            for (int i = 0; i < 20; i++)
                require(i == list[i].id, "shortlist exact ID");
    }
    puts("485 sampler partitions verified with distinct, crowded and tied logits");
}
void selection() {
    Arena a;
    a.alloc(20 * MiB);
    auto in = a.get<Input>(3);
    F scores = a.get<float>(3 * 262144);
    auto ids = a.get<int>(3 * 512);
    auto filter = a.get<BlockFilter>(1);
    std::mt19937 rng(18);
    for (int n : {513, 1027, 8192, 37500, 37501, 37502, 37503, 37888, 57500, 262144}) {
        printf("blocks=%d\n", n);
        vector<float> x(n * 3);
        vector<int> ref;
        Input meta[3] = {};
        for (int t = 0; t < 3; t++) {
            meta[t].pos = n * 4 - 1;
            vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            for (int j = 0; j < n; j++)
                x[t * n + j] = t == 0   ? float(rng() % 581321) * (n == 37501   ? .000017f
                                                                   : n == 37502 ? 1.7e-6f
                                                                   : n == 37503 ? 1.7e-5f
                                                                                : .0017f)
                               : t == 1 ? float(rng() % 7)
                                        : 0;
            std::stable_sort(order.begin(), order.end(),
                             [&](int i, int j) { return x[t * n + i] > x[t * n + j]; });
            order.resize(512);
            std::sort(order.begin(), order.end());
            ref.insert(ref.end(), order.begin(), order.end());
        }
        CHECK(cudaMemcpy(in, meta, sizeof(meta), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(scores, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        timeKernel("warp", 6, [&] { selectBlocks<<<1, 256>>>(in, scores, n, ids, true); });
        timeKernel("block", 6, [&] { parallelSelect<<<1, 512>>>(in, scores, n, ids); });
        parallelSelect<<<3, 512>>>(in, scores, n, ids);
        vector<int> actual(3 * 512);
        CHECK(cudaMemcpy(actual.data(), ids, actual.size() * 4, cudaMemcpyDeviceToHost));
        require(ref == actual, "ordered block selection mismatch");
        if (n <= 37888) {
            timeKernel("registers37", 40, [&] { registerSelect<37><<<1, 1024>>>(in, scores, n, ids); });
            registerSelect<37><<<3, 1024>>>(in, scores, n, ids);
            CHECK(cudaMemcpy(actual.data(), ids, actual.size() * 4, cudaMemcpyDeviceToHost));
            require(ref == actual, "register threshold mismatch");
            timeKernel("filter", 100, [&] { compactSelect(nullptr, in, scores, n, ids, filter); });
            BlockFilter h;
            CHECK(cudaMemcpy(&h, filter, sizeof(h), cudaMemcpyDeviceToHost));
            printf("candidates=%d bin=%d\n", h.count, h.threshold);
            for (int t = 0; t < 3; t++)
                compactSelect(nullptr, in + t, scores + t * n, n, ids + t * 512, filter);
            CHECK(cudaMemcpy(actual.data(), ids, actual.size() * 4, cudaMemcpyDeviceToHost));
            require(ref == actual, "filter threshold mismatch");
            for (int t = 0; t < 3; t++) {
                CHECK(cudaMemset(filter->bins, 0, sizeof(filter->bins)));
                compactSelect<true>(nullptr, in + t, scores + t * n, n, ids + t * 512, filter);
            }
            CHECK(cudaMemcpy(actual.data(), ids, actual.size() * 4, cudaMemcpyDeviceToHost));
            require(ref == actual, "global bin selection mismatch");
            for (int t = 0; t < 3; t++) {
                CHECK(cudaMemset(filter->bins, 0, sizeof(filter->bins)));
                compactSelect<true, true>(nullptr, in + t, scores + t * n, n, ids + t * 512, filter);
            }
            CHECK(cudaMemcpy(actual.data(), ids, actual.size() * 4, cudaMemcpyDeviceToHost));
            require(ref == actual, "compact selection or fallback mismatch");
        }
    }
}
void directoryTest() {
    Arena gpu, host;
    gpu.alloc(8 * MiB);
    host.alloc(4 * MiB, true);
    Bank bank{host.data, gpu.get<Byte>(3 * 256 * 4096), 4096, 4096, 203};
    for (int i = 0; i < 3 * 256 * 4096; i++)
        host.data[i] = Byte(i / 4096 + (i / 256) * 7 + i % 119);
    auto d = gpu.get<Directory>(1);
    auto ids = gpu.get<int>(8);
    Directory table{};
    for (int i = 0; i < 256; i++)
        table.slot[i] = i < bank.slots ? i : -1;
    CHECK(cudaMemcpy(d, &table, sizeof(table), cudaMemcpyHostToDevice));
    fillBank<<<dim3(8, 256, 3), 128>>>(bank, d, true);
    std::mt19937 rng(447);
    vector<int> order(256);
    std::iota(order.begin(), order.end(), 0);
    for (int t = 0; t < 100; t++) {
        if (t % 3 != 1)
            std::shuffle(order.begin(), order.end(), rng);
        CHECK(cudaMemcpy(ids, order.data(), 32, cudaMemcpyHostToDevice));
        lookupBank<<<1, 256>>>(d, ids);
        fillBank<<<dim3(24, 8, 3), 128>>>(bank, d, false);
        CHECK(cudaMemcpy(&table, d, sizeof(table), cudaMemcpyDeviceToHost));
        int selected[8];
        CHECK(cudaMemcpy(selected, ids, 32, cudaMemcpyDeviceToHost));
        int seen[256]{};
        for (int s : table.slot)
            if (s >= 0)
                require(s < bank.slots && !seen[s]++, "duplicate bank slot");
        for (int i = 0; i < 8; i++) {
            require(selected[i] >= 0 && selected[i] == table.slot[order[i]], "bank ID");
            for (int p = 0; p < 3; p++) {
                Byte data[4096];
                CHECK(cudaMemcpy(data, bank.base + 4096 * (p * bank.slots + selected[i]), 4096,
                                 cudaMemcpyDeviceToHost));
                require(!memcmp(data, host.data + 4096 * (p * 256 + order[i]), 4096), "cached weights");
            }
        }
    }
    printf("bank calls=%d misses=%d\n", table.calls, table.faults);
}
int main(int argc, char **argv) try {
    size_t avail, total;
    CHECK(cudaMemGetInfo(&avail, &total));
    require(avail > 2ull * 1024 * MiB, "GPU busy");
    Weights w("C:/models/Qwen4-35B-A3B");
    if (argc > 1 && string(argv[1]) == "head") {
        headTest(w);
        return 0;
    }
    bool stripes = argc > 1 && string(argv[1]) == "stripes";
    matrices(w, argc > 1, stripes);
    if (stripes)
        return 0;
    splitScheduleTest();
    experts(w);
    headTest(w);
    routerTest();
    poolTest();
    poolTest<true>();
    samplerPartitions();
    selection();
    directoryTest();
    puts("bitwise matrix, routing cache, exact sparse selection passed");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "error %s\n", e.what());
    return 1;
}