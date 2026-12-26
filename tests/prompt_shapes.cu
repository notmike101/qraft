// Exact prefill projections. Run both orders and rotate the weight planes
// to avoid timing a single small tensor repeatedly from cache.
#include "../src/engine.cuh"
#include <cuda_profiler_api.h>
#include <array>
#include <random>

namespace {
constexpr int copies = 6, passes = 8;
struct Shape { int rows, tokens, unroll, stripe, blocks; };

template<int N, int M, int Pitch>
void compare(Tensor t, const string &key, int batch, int sample) {
    require(t.type == Q8 && t.cols == N && t.rows == M && t.planes == 1, "Q8 shape");
    Arena mem;
    mem.alloc(128 * MiB);
    auto raw = mem.get<Byte>(t.bytes);
    CHECK(cudaMemcpy(raw, t.host, t.bytes, cudaMemcpyHostToDevice));
    std::array<Byte *, copies> planes;
    for (auto &dst : planes) {
        dst = mem.get<Byte>(t.bytes);
        packQ8<<<(N * M / 128 + 7) / 8, 256>>>(raw, dst, N * M / 128);
    }
    std::vector<float> input(Pitch * batch), gold(M * batch + 32), got(gold.size());
    std::mt19937 rng(5800 + batch);
    for (float &v : input) v = (int(rng() % 99991) - 50000) / 9711.f;
    F x = mem.get<float>(input.size()), y = mem.get<float>(gold.size());
    CHECK(cudaMemcpy(x, input.data(), input.size()*4, cudaMemcpyHostToDevice));

    // Match the v57 prefill dispatcher, including the 260-wide HC stride.
    prefill.packed = prefill.square = prefill.denseScatter = prefill.stripes = true;
    prefill.staticQ8 = prefill.batchQ8 = true;
    constexpr int count = M == 260 ? 6 : 10;
    auto run = [&](int mode, int plane) -> Shape {
        t.gpu = planes[plane];
        if (!mode) {
            linear(nullptr, t, x, y, batch, nullptr, false, Pitch);
            return {0,0,0,0,0};
        }
#define TRY(I,R,T,U,S,L) case I: { \
        static_assert(((M+4*R-1)/(4*R))%S == 0); \
        dim3 grid((M+4*R-1)/(4*R), (batch+T-1)/T); \
        staticPrompt<R,T,U,S,L,false,N,Pitch><<<grid,128>>>(t.gpu,x,y,M,batch); \
        return {R,T,U,S,L}; }
        if constexpr (M == 260) {
            switch (mode) {
                TRY(1,4,8,2,1,5)
                TRY(2,4,16,1,1,4)
                TRY(3,4,16,2,1,4)
                TRY(4,4,16,4,1,3)
                TRY(5,4,24,1,1,3)
            }
        } else {
            switch (mode) {
                TRY(1,4,8,2,4,5)
                TRY(2,4,16,1,4,4)
                TRY(3,4,16,2,4,4)
                TRY(4,4,16,2,8,4)
                TRY(5,8,4,2,4,5)
                TRY(6,8,8,1,4,4)
                TRY(7,8,8,2,4,4)
                TRY(8,8,8,2,8,4)
                TRY(9,8,8,4,4,3)
            }
        }
#undef TRY
        throw std::runtime_error("invalid projection arm");
    };
    require(sample < count, "arm out of range");
    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    // The first pass is untimed. Poison the whole allocation so that a missed
    // element or a store into the guard cannot match a finite reference.
    for (int pass = -1; pass < passes; ++pass) {
        for (int j = 0; j < count; ++j) {
            int arm = pass < 0 || !(pass & 1) ? j : count-1-j;
            if (sample >= 0 && arm && arm != sample) continue;
            if (pass < 0) {
                CHECK(cudaMemset(y, 0xff, got.size() * 4));
                run(arm, 0);
                CHECK(cudaMemcpy(got.data(), y, got.size()*4, cudaMemcpyDeviceToHost));
                if (!arm) {
                    for (int k=0; k<M*batch; ++k)
                        require(std::isfinite(got[k]), "invalid control output");
                    gold = got;
                } else {
                    require(!memcmp(got.data(), gold.data(), gold.size()*4), "projection mismatch");
                }
                continue;
            }
            if (sample >= 0) {
                if (!arm) CHECK(cudaProfilerStart());
                run(arm, 0);
                CHECK(cudaDeviceSynchronize());
                if (arm == sample) {
                    CHECK(cudaProfilerStop());
                    break;
                }
                continue;
            }
            CHECK(cudaEventRecord(begin));
            Shape shape{};
            for (int k=0; k<copies; ++k) shape = run(arm, k);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, begin, end));
            printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.5f\n",
                   key.c_str(),batch,N,M,Pitch,batch*M,pass,arm,shape.rows,shape.tokens,
                   shape.unroll,shape.stripe,shape.blocks,1000.f*ms/copies);
        }
        if (sample >= 0 && pass >= 0) break;
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc, char **argv) try {
    require(argc == 1 || argc == 3, "usage: prompt_shapes [tensor-key arm]");
    Weights w("C:/models/Qwen4-35B-A3B");
    int sample = argc == 3 ? std::stoi(argv[2]) : -1;
    require(argc == 1 || sample >= 0, "invalid sample");
    bool matched = false;
    puts("key,batch,n,m,pitch,exact,pass,arm,rows,tokens,unroll,stripe,blocks,us");
    for (int batch : {256,240,64}) {
        if (sample >= 0 && batch != 256) break;
#define CASE(K,N,M,P) if (sample < 0 || string(argv[1]) == K) { \
            compare<N,M,P>(w.a.tensors.at(K),K,batch,sample); matched=true; }
        CASE("blk.0.ssm_out.weight",4096,2048,4096)
        CASE("blk.0.hc_attn_down_inject.weight",8192,260,8192)
        CASE("blk.0.hc_attn_up.weight",256,8192,260)
        CASE("blk.0.ffn_up_shexp.weight",2048,512,2048)
        CASE("blk.0.ffn_down_shexp.weight",512,2048,512)
#undef CASE
        fflush(stdout);
    }
    require(matched, "unknown tensor key");
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
