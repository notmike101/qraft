// Check the two activation layouts independently of sampler agreement.
#include "../src/engine.cuh"
#include <random>

static void same(C want, C got, int count, const char *where) {
    std::vector<float> a(count), b(count);
    CHECK(cudaMemcpy(a.data(), want, count * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(b.data(), got, count * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i)
        if (!std::isfinite(a[i]) || memcmp(&a[i], &b[i], sizeof(float)))
            throw std::runtime_error(string(where) + " mismatch at " + std::to_string(i));
}

template<int T, bool Packed>
void mixCase(B w, C low, C norm, F y, F dst) {
    if constexpr (T == 4 || T == 8)
        blockMix<T, Packed><<<64 * T, 128>>>(w, low, norm, y, dst);
    else
        launchMixRows<T, 1, 1, T == 6 ? 64 : 128, Packed>(nullptr, w, low, norm, y, T, dst);
}

template<int T>
void check(Arena &pool, B w, C raw, C low, C norm, C partial) {
    constexpr int size = 4096 * T;
    auto inputs = pool.get<Input>(T);
    F plain = pool.get<float>(size), extra = pool.get<float>(size);
    F ref = pool.get<float>(size + 32), dst = pool.get<float>(size + 32);
    auto reset = [&]() {
        CHECK(cudaMemset(ref, 0, (size + 32) * sizeof(float)));
        CHECK(cudaMemset(dst, 0, (size + 32) * sizeof(float)));
    };
    auto pack = [&](int width) {
        packInputs<<<dim3(width / 512, T), 128>>>(plain, reinterpret_cast<float4 *>(ref), width, width);
    };
    if constexpr (T > 1) {
        reset();
        mixCase<T, false>(w, low, norm, plain, nullptr);
        pack(2048);
        mixCase<T, true>(w, low, norm, extra, dst);
        same(plain, extra, size / 2, "mixed input");
        same(ref, dst, size + 32, "packed mixed input");

        reset();
        CHECK(cudaMemcpy(plain, norm, size * sizeof(float), cudaMemcpyDeviceToDevice));
        CHECK(cudaMemcpy(extra, norm, size * sizeof(float), cudaMemcpyDeviceToDevice));
        gated<><<<32 * T, 128>>>(plain, raw, low);
        pack(4096);
        gated<true><<<32 * T, 128>>>(extra, raw, low, dst);
        same(ref, dst, size + 32, "packed gated output");
        same(norm, extra, size, "gate source");
    }
    for (int n : {1, 63, 64, 65, 1984, 1985, 2047, 2048, 2049, 150000}) {
        std::vector<Input> batch(T);
        for (int t = 0; t < T; ++t)
            batch[t].pos = n + t - 1;
        CHECK(cudaMemcpy(inputs, batch.data(), T * sizeof(Input), cudaMemcpyHostToDevice));
        reset();
        dim3 grid(16, T);
        combine<><<<grid, 256>>>(inputs, raw, partial, 33, plain);
        pack(4096);
        combine<false, true><<<grid, 256>>>(inputs, raw, partial, 33, extra);
        same(plain, extra, size, "warp combine");
        combine<true><<<grid, 256>>>(inputs, raw, partial, 33, dst);
        same(ref, dst, size + 32, "packed combine");
        CHECK(cudaMemset(dst, 0, size * sizeof(float)));
        combine<true, true><<<grid, 256>>>(inputs, raw, partial, 33, dst);
        same(ref, dst, size + 32, "packed warp combine");
    }
    printf("width=%d all activation bytes and guards match\n", T);
}

int main() try {
    Arena pool;
    pool.alloc(32 * MiB);
    std::mt19937 gen(57);
    auto fill = [&](int count, bool attention = false) {
        F p = pool.get<float>(count);
        std::vector<float> values(count);
        for (int i = 0; i < count; ++i) {
            float x = (int(gen() % 20001) - 10000) * .0003f;
            if (attention && i % 258 == 257) x = 4.f + x;
            values[i] = x;
        }
        CHECK(cudaMemcpy(p, values.data(), count * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    };
    std::vector<Byte> weights(8192 * 272);
    for (int i = 0; i < 8192 * 256; ++i)
        weights[i] = Byte(gen());
    for (int i = 8192 * 256; i < int(weights.size()); i += 2) {
        half scale = __float2half((1 + gen() % 101) * .00001f);
        memcpy(&weights[i], &scale, sizeof(scale));
    }
    auto w = pool.get<Byte>(weights.size());
    CHECK(cudaMemcpy(w, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    auto raw = fill(8 * 12288), low = fill(8 * 260), norm = fill(8 * 8192);
    auto partial = fill(8 * 16 * 33 * 258, true);
    check<1>(pool, w, raw, low, norm, partial);
    check<2>(pool, w, raw, low, norm, partial);
    check<3>(pool, w, raw, low, norm, partial);
    check<4>(pool, w, raw, low, norm, partial);
    check<6>(pool, w, raw, low, norm, partial);
    check<8>(pool, w, raw, low, norm, partial);
    CHECK(cudaDeviceSynchronize());
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
