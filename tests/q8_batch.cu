// Shape sweep for lossless Q8_0 prefill tiles. The control is the live
// dispatch with the v13 flags, including the 260-channel residual paths.
#include "../src/engine.cuh"
#include <array>
#include <random>
#include <cuda_profiler_api.h>

template <int R, int T, int U, int S> void tile(B w, C x, F y, int n, int m, int pitch, int b) {
    require(m % R == 0 && (S == 0 || m % (4 * R * S) == 0), "invalid output tile");
    packedMatrix<R, T, true, false, U, S>
        <<<dim3((m + 4 * R - 1) / (4 * R), (b + T - 1) / T), 128>>>(w, x, y, n, m, pitch, b);
}
void bench(Tensor t, const string &key, int b, bool profile) {
    int n = t.cols, m = t.rows, pitch = n == 256 ? 260 : n;
    require(t.type == Q8 && n % 128 == 0, "packed Q8 shape");
    Arena a;
    a.alloc(2 * t.bytes + size_t(m + pitch) * b * 4 + MiB);
    auto raw = a.get<Byte>(t.bytes), w = a.get<Byte>(t.bytes);
    F x = a.get<float>(pitch * b), y = a.get<float>(m * b);
    CHECK(cudaMemcpy(raw, t.host, t.bytes, cudaMemcpyHostToDevice));
    packQ8<<<(n * m / 128 + 7) / 8, 256>>>(raw, w, n * m / 128);
    t.gpu = w;
    vector<float> input(pitch * b), gold(m * b), out(m * b);
    std::mt19937 rng(14001);
    for (float &v : input)
        v = float(int(rng() % 41673) - 20379) / 13777.f;
    CHECK(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
    prefill.packed = prefill.square = prefill.denseScatter = prefill.stripes = true;
    auto run = [&](int i) {
        if (!i)
            linear(nullptr, t, x, y, b, nullptr, false, pitch);
        else if (m == 260) {
            switch (i) {
            case 1:
                tile<4, 8, 1, 0>(w, x, y, n, m, pitch, b);
                break;
            case 2:
                tile<4, 8, 2, 0>(w, x, y, n, m, pitch, b);
                break;
            case 3:
                tile<4, 8, 4, 0>(w, x, y, n, m, pitch, b);
                break;
            case 4:
                tile<4, 16, 1, 0>(w, x, y, n, m, pitch, b);
                break;
            case 5:
                tile<4, 16, 2, 0>(w, x, y, n, m, pitch, b);
                break;
            case 6:
                tile<4, 16, 4, 0>(w, x, y, n, m, pitch, b);
                break;
            case 7:
                tile<4, 24, 1, 0>(w, x, y, n, m, pitch, b);
                break;
            }
        } else {
            switch (i) {
            case 1:
                tile<8, 8, 1, 4>(w, x, y, n, m, pitch, b);
                break;
            case 2:
                tile<8, 8, 2, 4>(w, x, y, n, m, pitch, b);
                break;
            case 3:
                tile<8, 8, 4, 4>(w, x, y, n, m, pitch, b);
                break;
            case 4:
                tile<8, 8, 1, 0>(w, x, y, n, m, pitch, b);
                break;
            case 5:
                tile<8, 8, 4, 0>(w, x, y, n, m, pitch, b);
                break;
            case 6:
                tile<8, 12, 1, 4>(w, x, y, n, m, pitch, b);
                break;
            case 7:
                tile<8, 12, 2, 4>(w, x, y, n, m, pitch, b);
                break;
            case 8:
                tile<4, 8, 2, 4>(w, x, y, n, m, pitch, b);
                break;
            case 9:
                tile<8, 8, 1, 8>(w, x, y, n, m, pitch, b);
                break;
            case 10:
                tile<8, 8, 2, 8>(w, x, y, n, m, pitch, b);
                break;
            case 11:
                tile<8, 8, 4, 8>(w, x, y, n, m, pitch, b);
                break;
            }
        }
    };
    int count = m == 260 ? 8 : 12;
    vector<vector<float>> times(count);
    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int pass = 0; pass < 8; pass++)
        for (int j = 0; j < count; j++) {
            int i = pass % 2 ? count - 1 - j : j;
            if (!pass) {
                CHECK(cudaMemset(y, 0xff, out.size() * 4));
                run(i);
                CHECK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
                if (!i) {
                    for (float v : out)
                        require(std::isfinite(v), "nonfinite control");
                    gold = out;
                } else
                    require(!memcmp(out.data(), gold.data(), out.size() * 4), "Q8 tile mismatch");
            }
            CHECK(cudaEventRecord(begin));
            for (int k = 0; k < 5; k++)
                run(i);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, begin, end));
            times[i].push_back(ms * 200);
        }
    int best = 0;
    for (int i = 0; i < count; i++) {
        auto &v = times[i];
        std::sort(v.begin(), v.end());
        if (v[3] + v[4] < times[best][3] + times[best][4])
            best = i;
        printf("%s,%d,%d,%d,%zu,%d,%.3f\n", key.c_str(), b, n, m, out.size(), i, (v[3] + v[4]) * .5f);
    }
    fflush(stdout);
    if (profile) {
        CHECK(cudaProfilerStart());
        run(0);
        run(best);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
int main(int argc, char **argv) try {
    Weights w("C:/models/Qwen4-35B-A3B");
    puts("key,batch,n,m,exact,mode,us");
    for (const string &key :
         {"blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.3.attn_q.weight",
          "blk.3.attn_output.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
          "blk.0.ffn_up_shexp.weight", "blk.0.ffn_down_shexp.weight", "blk.3.attn_k.weight"}) {
        if (argc == 2 && key != argv[1])
            continue;
        auto t = w.a.tensors.at(key);
        if (argc == 1)
            bench(t, key, 240, false);
        bench(t, key, 256, argc == 2);
    }
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
