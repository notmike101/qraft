#include "../src/qsa.cuh"
#include <numeric>
#include <cmath>
#include <random>
#include <vector>
#include <iostream>

template <class T> struct Buffer {
    T *p;
    size_t size;
    explicit Buffer(size_t n) : size(n) { CHECK(cudaMallocManaged(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    T &operator[](size_t i) { return p[i]; }
};
void checkPreparation() {
    constexpr int n = 256, stride = 37628;
    Buffer<Input> in(n);
    Buffer<half> index(stride * 128), ref(stride * 128);
    Buffer<float> key(n * 128), w(128), gamma(128), q(n * 512), original(n * 512), tail(512), gold(512);
    Cache a{nullptr, index.p, tail.p}, b{nullptr, ref.p, gold.p};
    std::mt19937 rng(72);
    auto sample = [&]() { return (int(rng() % 15779) - 7889) / 3179.f; };
    for (int i = 0; i < n * 128; i++)
        key[i] = sample();
    for (int i = 0; i < 128; i++) {
        w[i] = sample();
        gamma[i] = sample();
    }
    for (int i = 0; i < 512; i++)
        tail[i] = gold[i] = sample();
    CHECK(cudaMemset(index.p, 0, 2 * stride * 128));
    CHECK(cudaMemset(ref.p, 0, 2 * stride * 128));
    CHECK(cudaDeviceSynchronize());
    int pos = 149744;
    for (int batch : {256, 1, 1, 1, 1, 3, 7, 13, 4, 1, 64}) {
        for (int i = 0; i < batch; i++)
            in[i].pos = pos + i;
        for (int i = 0; i < batch * 512; i++)
            q[i] = original[i] = sample();
        pool<<<1, 128>>>(in.p, key.p, gamma.p, b, batch);
        indexQuery<<<4 * batch, 128>>>(in.p, original.p, w.p);
        prepareIndex<<<4 * batch + (batch + 3) / 4, 128>>>(in.p, q.p, w.p, key.p, gamma.p, a, batch);
        CHECK(cudaDeviceSynchronize());
        require(!memcmp(q.p, original.p, 4 * batch * 512), "index queries");
        require(!memcmp(tail.p, gold.p, 512 * 4), "index tail");
        require(!memcmp(index.p, ref.p, 2 * stride * 128), "index pooled keys");
        pos += batch;
    }
    puts("exact fused preparation, raw tail and pooled keys");
}
void tiledScores(int start, int batch) {
    int stride = (start + batch + 3) / 4;
    Buffer<Input> in(batch);
    Buffer<half> index(stride * 128);
    Buffer<float> query(batch * 512), scores(batch * stride);
    Cache c{nullptr, index.p, nullptr};
    std::mt19937 rng(345);
    auto random = [&]() { return (int(rng() % 77771) - 38885) / 20571.f; };
    for (int t = 0; t < batch; t++)
        in[t].pos = start + t;
    for (int i = 0; i < stride * 128; i++)
        index[i] = __float2half(random());
    for (int i = 0; i < batch * 512; i++)
        query[i] = random();
    std::vector<float> gold;
    auto measure = [&](int tile, int blocks, auto op) {
        CHECK(cudaMemset(scores.p, 0xff, scores.size * 4));
        op();
        CHECK(cudaDeviceSynchronize());
        if (gold.empty())
            gold.assign(scores.p, scores.p + scores.size);
        require(!memcmp(scores.p, gold.data(), scores.size * 4), "tile vs scalar scores or mask");
        cudaEvent_t a, b;
        CHECK(cudaEventCreate(&a));
        CHECK(cudaEventCreate(&b));
        op();
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < 10; i++)
            op();
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        CHECK(cudaEventDestroy(a));
        CHECK(cudaEventDestroy(b));
        printf("start %d batch %d tile %d blocks %d exact=%zu us=%.2f\n", start, batch, tile, blocks,
               scores.size, 100 * ms);
    };
    measure(0, 1024, [&] { score<<<dim3(1024, batch), 128>>>(in.p, query.p, c, scores.p, stride); });
    for (int blocks : {64, 256, 1024}) {
#define TILE(T)                                                                                                \
    measure(T, blocks, [&] {                                                                                   \
        scoreTile<T><<<dim3(blocks, (batch + T - 1) / T), 128>>>(in.p, query.p, c, scores.p, stride, batch);   \
    })
        TILE(1);
        TILE(2);
        TILE(3);
        TILE(4);
#undef TILE
#define GROUP(W, T)                                                                                            \
    measure(100 * W + T, blocks, [&] {                                                                         \
        scoreGroups<W, T>                                                                                      \
            <<<dim3(blocks, (batch + T - 1) / T), 128>>>(in.p, query.p, c, scores.p, stride, batch);           \
    })
        GROUP(16, 1);
        GROUP(16, 2);
        GROUP(16, 3);
        GROUP(8, 1);
        GROUP(8, 2);
        GROUP(4, 1);
#undef GROUP
    }
}
// Exercise the general selector past the 74-tile fast path. Force the
// winning page to be the newest complete page, and poison all future rows.
void checkLongSelection() {
    constexpr int stride = 65536, batch = 8;
    Buffer<Input> in(batch);
    Buffer<float> scores(stride * batch);
    Buffer<int> ids(512 * batch);
    for (int end : {151552, 151556, 177017, 219602, 262144}) {
        for (int t = 0; t < batch; ++t) {
            in[t].pos = end - batch + t;
            int n = (in[t].pos + 1) / 4;
            for (int j = 0; j < stride; ++j)
                scores[t * stride + j] = j >= n ? 999.f : j == n - 1 ? 500.f : float((j * 137 + t) % 211);
        }
        parallelSelect<<<batch, 512>>>(in.p, scores.p, stride, ids.p);
        CHECK(cudaDeviceSynchronize());
        for (int t = 0; t < batch; ++t) {
            vector<int> order((in[t].pos + 1) / 4);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return scores[t * stride + a] > scores[t * stride + b]; });
            order.resize(512);
            std::sort(order.begin(), order.end());
            require(std::equal(order.begin(), order.end(), ids.p + t * 512), "long selection or tie order");
        }
    }
    puts("exact 512 selected pages across 40 long-context rows");
}
int main() try {
    size_t avail, total;
    CHECK(cudaMemGetInfo(&avail, &total));
    require(avail > 512ull * 1024 * 1024, "test needs headroom");
    checkPreparation();
    checkLongSelection();
    tiledScores(219594, 8);
    tiledScores(149999, 1);
    tiledScores(2046, 13);
    tiledScores(74880, 256);
    tiledScores(149744, 256);
    const int cap = 4101, stride = (cap + 3) / 4;
    Buffer<Input> in(1);
    Buffer<int> ids(512);
    Buffer<half> kv(cap * 1024), index(stride * 128);
    Buffer<float> scores(stride), same(stride), tail(512), q(8192), query(512), part(16 * 33 * 258), out(4096),
        raw(128 * 7), gamma(128);
    Cache cache{kv.p, index.p, tail.p};
    std::mt19937 rng(113);
    auto random = [&]() { return (int(rng() % 2001) - 1000) / 1024.f; };
    for (int i = 0; i < cap * 1024; i++)
        kv[i] = __float2half(random());
    for (int i = 0; i < stride * 128; i++)
        index[i] = __float2half(random());
    for (int i = 0; i < 8192; i++)
        q[i] = random();
    for (int i = 0; i < 512; i++)
        query[i] = random();
    for (int n : {1, 3, 4, 5, 63, 64, 65, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 2055, 2056, 4099, 4100}) {
        in[0].pos = n - 1;
        score<<<dim3(64, 1), 128>>>(in.p, query.p, cache, scores.p, stride);
        decodeScores<<<64, 128>>>(in.p, query.p, cache, same.p);
        CHECK(cudaDeviceSynchronize());
        if (n / 4 > 512)
            require(std::equal(scores.p, scores.p + n / 4, same.p), "decode index scores");
        selectBlocks<<<1, 256>>>(in.p, scores.p, stride, ids.p);
        CHECK(cudaDeviceSynchronize());
        vector<int> simple(ids.p, ids.p + 512);
        selectBlocks<<<1, 256>>>(in.p, scores.p, stride, ids.p, true);
        CHECK(cudaDeviceSynchronize());
        if (n / 4 > 512)
            require(std::equal(simple.begin(), simple.end(), ids.p), "parallel compaction");
        attend<<<dim3(33, 16, 1), 256>>>(in.p, q.p, cache, ids.p, part.p, 33);
        combine<<<dim3(16, 1), 256>>>(in.p, q.p, part.p, 33, out.p);
        CHECK(cudaDeviceSynchronize());
        vector<float> original(out.p, out.p + 4096);
        CHECK(cudaMemset(out.p, 0, 4096 * 4));
        CHECK(cudaMemset(part.p, 0, 16 * 33 * 258 * 4));
        attendTile<4><<<dim3(33, 4, 1), 256>>>(in.p, q.p, cache, ids.p, part.p, 33);
        combine<<<dim3(16, 1), 256>>>(in.p, q.p, part.p, 33, out.p);
        CHECK(cudaDeviceSynchronize());
        require(!memcmp(original.data(), out.p, 4096 * 4), "grouped attention mismatch");
        vector<int> order(n / 4);
        std::iota(order.begin(), order.end(), 0);
        if (n / 4 > 512) {
            vector<double> ref(n / 4);
            for (int b : order) {
                for (int h = 0; h < 4; h++) {
                    double z = 0;
                    for (int j = 0; j < 128; j++)
                        z += double(query[h * 128 + j]) * __half2float(index[b * 128 + j]);
                    ref[b] += std::max(0., z) / sqrt(128.);
                }
                require(abs(ref[b] - scores[b]) < 2e-4, "index score");
            }
            std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return ref[i] > ref[j]; });
            order.resize(512);
            std::sort(order.begin(), order.end());
            for (int j = 0; j < 512; j++)
                require(ids[j] == order[j], "selection at " + std::to_string(n));
        }
        vector<int> positions;
        for (int b : order)
            for (int i = 0; i < 4; i++)
                positions.push_back(4 * b + i);
        for (int i = n / 4 * 4; i < n; i++)
            positions.push_back(i);
        double worst = 0;
        for (int h : {0, 7, 8, 15}) {
            vector<double> y(256);
            double denom = 0;
            for (int j : positions) {
                int off = j * 1024 + (h / 8) * 256;
                double dot = 0;
                for (int i = 0; i < 256; i++)
                    dot += double(q[h * 512 + i]) * __half2float(kv[off + i]);
                double a = exp(dot / 16);
                denom += a;
                for (int i = 0; i < 256; i++)
                    y[i] += a * __half2float(kv[off + 512 + i]);
            }
            for (int i = 0; i < 256; i++) {
                double expected = y[i] / denom / (1 + exp(-double(q[h * 512 + 256 + i])));
                require(std::isfinite(out[h * 256 + i]), "finite output");
                worst = std::max(worst, abs(expected - out[h * 256 + i]));
            }
        }
        require(worst < 2e-4, "attention");
        printf("length=%d positions=%zu max_err=%g\n", n, positions.size(), worst);
    }
    // An exact tie on the cutoff must keep the lower IDs.
    std::fill(scores.p, scores.p + stride, 0.f);
    selectBlocks<<<1, 256>>>(in.p, scores.p, stride, ids.p, true);
    CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < 512; i++)
        require(ids[i] == i, "tied IDs");

    // Check that splitting a pooled block across calls preserves RoPE at 4*b.
    Buffer<Input> partIn(7);
    for (int j = 0; j < 128; j++)
        gamma[j] = 1.f + random() * .1f;
    for (int j = 0; j < 7; j++) {
        partIn[j].pos = 4092 + j;
        for (int i = 0; i < 128; i++)
            raw[j * 128 + i] = random();
    }
    pool<<<1, 128>>>(partIn.p, raw.p, gamma.p, cache, 3);
    pool<<<1, 128>>>(partIn.p + 3, raw.p + 384, gamma.p, cache, 4);
    CHECK(cudaDeviceSynchronize());
    double sum = 0, a[128] = {};
    for (int i = 0; i < 128; i++) {
        for (int j = 0; j < 4; j++)
            a[i] += raw[j * 128 + i] / 4.;
        sum += a[i] * a[i];
    }
    for (int i = 0; i < 128; i++)
        a[i] = a[i] * gamma[i] / sqrt(sum / 128 + 1e-6);
    for (int i = 0; i < 128; i++) {
        double angle = 4092 * pow(1e7, -double(i % 32) / 32);
        double expected = i >= 64 ? a[i] : a[i] * cos(angle) + (i < 32 ? -a[i + 32] : a[i - 32]) * sin(angle);
        require(abs(expected - __half2float(index[1023 * 128 + i])) < .003, "pool and rotary");
    }
    puts("selection ties and split pooling passed");
    return 0;
} catch (const std::exception &ex) {
    fprintf(stderr, "%s\n", ex.what());
    return 1;
}
