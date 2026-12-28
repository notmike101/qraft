// Identical Q8 weights and activation bits for every path. Time preparation
// and the product together, in both orders, rotating the weight addresses.
#include "../src/engine.cuh"
#include "../src/zipped_prompt.cuh"
#include <cuda_profiler_api.h>
#include <random>
#ifdef PROMPT_LIVE
#include "prompt_live.cuh"
#elif defined(PROMPT_TAIL)
#include "prompt_tail.cuh"
#elif defined(PROMPT_FOLD)
#include "prompt_fold.cuh"
#elif defined(PROMPT_SPAN)
#include "prompt_span.cuh"
#elif defined(PAIR_WORDS)
#include "pair_words.cuh"
#elif defined(SHARED_INPUT)
#include "shared_input.cuh"
#elif defined(RESIDUAL_Q8)
#include "residual_arms.cuh"
#endif

namespace {
#ifdef PROMPT_LIVE
constexpr int arms = prompt_live::arms, copies = 4, passes = 10;
#elif defined(PROMPT_TAIL)
constexpr int arms = 4, copies = 4, passes = 20;
#elif defined(PROMPT_FOLD)
constexpr int arms = 7, copies = 4, passes = 10;
#elif defined(PROMPT_GRID)
constexpr int arms = 10, copies = 4, passes = 10;
#elif defined(PROMPT_SPAN)
constexpr int arms = prompt_span::arms, copies = 4, passes = 10;
#elif defined(PAIR_WORDS)
constexpr int arms = pair_words::arms, copies = 4, passes = 10;
#elif defined(SHARED_INPUT)
constexpr int arms = activation_test::arms, copies = 4, passes = 8;
#elif defined(RESIDUAL_Q8)
constexpr int arms = 21, copies = 6, passes = 8;
#else
constexpr int arms = 14, copies = 4, passes = 8;
#endif

template<int N, int Pitch = N>
void compare(Tensor t, const string &key, int batch, int seed, int profile) {
    int m = t.rows;
    require(t.type==Q8 && t.cols==N && t.planes==1 && (m%512==0 || (N==8192 && m==260)) && batch%16==0, "zip shape");
    Arena arena;
#ifdef PAIR_WORDS
    arena.alloc(320 * MiB);
#else
    arena.alloc(256 * MiB);
#endif
    auto raw = arena.get<Byte>(t.bytes);
    CHECK(cudaMemcpy(raw, t.host, t.bytes, cudaMemcpyHostToDevice));
    Byte *planes[copies];
    for (auto &w : planes) {
        w = arena.get<Byte>(t.bytes);
        packQ8<<<N*m/1024,256>>>(raw, w, N*m/128);
    }
#ifdef PAIR_WORDS
    Byte *paired[copies];
    for (int j=0; j<copies; ++j) {
        paired[j] = arena.get<Byte>(t.bytes);
        pair_words::repack<<<N*m/2048,256>>>(planes[j],paired[j],N*m/256);
    }
#endif
    vector<float> input(batch*Pitch), gold(batch*m+32), got(gold.size());
    std::mt19937 rng(seed+batch);
    for (float &x : input) x = (int(rng()%50001)-25000)/13713.f;
    if constexpr (Pitch>N)
        for (int j=0;j<batch;++j)
            std::fill(input.begin()+j*Pitch+N, input.begin()+(j+1)*Pitch, NAN);
    F x = arena.get<float>(input.size());
    F y = arena.get<float>(got.size());
#ifdef SHARED_INPUT
    int elements = batch*N+N*m/32;
#else
    int elements = batch*N;
#endif
    F panel = arena.get<float>(elements+32);
    CHECK(cudaMemcpy(x, input.data(), input.size()*4, cudaMemcpyHostToDevice));
    prefill.packed = prefill.stripes = prefill.square = prefill.denseScatter = true;
    prefill.staticQ8 = prefill.shapeQ8 = prefill.batchQ8 = true;
    auto run = [&](int arm, int plane) {
        t.gpu = planes[plane];
#ifdef PROMPT_LIVE
        prompt_live::run<N>(arm,t.gpu,x,y,panel,m,batch);
#elif defined(PROMPT_TAIL)
        prompt_tail::run(arm,t.gpu,x,y,panel,batch);
#elif defined(PROMPT_FOLD)
        prompt_fold::run<N,Pitch>(arm,t.gpu,x,y,panel,m,batch);
#elif defined(PROMPT_GRID)
        // Arms 0-7 differ only in grid geometry. Keep the same column,
        // row and reduction tile. The last two change warps per block
        // while preserving 64 rows per stripe.
        switch (arm) {
#define GRID(I,S) case I: zipProjection<N,4,4,16,4,3,S>(nullptr,t.gpu,x,y,panel,m,batch); break
            GRID(0,4);
            GRID(1,1);
            GRID(2,2);
            GRID(3,8);
            GRID(4,16);
            GRID(5,32);
            GRID(6,64);
            GRID(7,128);
#undef GRID
            case 8: zipProjection<N,4,4,16,4,6,8,false,N,64>(nullptr,t.gpu,x,y,panel,m,batch); break;
            case 9: zipProjection<N,4,4,16,4,1,2,false,N,256>(nullptr,t.gpu,x,y,panel,m,batch); break;
        }
#elif defined(PROMPT_SPAN)
        prompt_span::run<N>(arm,t.gpu,x,y,panel,m,batch);
#elif defined(PAIR_WORDS)
        pair_words::run<N>(arm,t.gpu,paired[plane],x,y,panel,m,batch);
#elif defined(SHARED_INPUT)
        activation_test::run<N>(arm,t.gpu,x,y,panel,m,batch);
#elif defined(RESIDUAL_Q8)
        residualProbe<N,Pitch>(arm,t,x,y,panel,m,batch);
#else
        switch (arm) {
            case 0: linear(nullptr, t, x, y, batch); break;
#define TRY(I, ...) case I: zipProjection<N,__VA_ARGS__>(nullptr,t.gpu,x,y,panel,m,batch); break
            // vector width, rows, positions, unroll, min blocks, stripe, broadcast
            TRY(1,  1,4,16,2,4,4);
            TRY(2,  2,4,16,2,4,4);
            TRY(3,  4,4,16,2,4,4);
            TRY(4,  4,4,16,1,4,4);
            TRY(5,  4,4,16,2,3,8);
            TRY(6,  4,4,16,4,3,4);
            TRY(7,  4,4,16,2,4,4,true);
            TRY(8,  4,8,8,2,4,4);
            TRY(9,  2,8,8,2,4,8);
            TRY(10, 4,8,8,1,4,8);
            TRY(11, 4,8,8,2,4,4,true);
            TRY(12, 4,8,16,1,2,4);
            TRY(13, 4,8,16,2,2,4);
#undef TRY
        }
#endif
    };
    for (int arm = 0; arm < arms; ++arm) {
        if (profile && arm && arm != profile) continue;
        CHECK(cudaMemset(y, 255, got.size()*4));
        CHECK(cudaMemset(panel, 255, (elements+32)*4));
        run(arm, 0);
        CHECK(cudaMemcpy(got.data(), y, got.size()*4, cudaMemcpyDeviceToHost));
        unsigned guard[32];
        CHECK(cudaMemcpy(guard, panel+elements, sizeof(guard), cudaMemcpyDeviceToHost));
        for (auto v : guard) require(v==~0u, "panel overrun");
        if (!arm) {
            for (int j=0; j<batch*m; ++j) require(std::isfinite(got[j]), "invalid reference");
            gold = got;
        } else
            require(!memcmp(got.data(), gold.data(), got.size()*4), "zip output mismatch");
    }
    if (profile) {
        CHECK(cudaProfilerStart());
        run(0,1);
        run(profile,2);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    for (int pass=0; pass<passes; ++pass) {
        for (int j=0; j<arms; ++j) {
            int arm = (pass + seed) % 2 ? arms-1-j : j;
            CHECK(cudaEventRecord(a));
            for (int k=0; k<copies; ++k) run(arm, k);
            CHECK(cudaEventRecord(b));
            CHECK(cudaEventSynchronize(b));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, a, b));
            printf("%s,%d,%d,%d,%d,%d,%d,%d,%.5f\n",key.c_str(),N,m,batch,seed,pass,arm,batch*m,1000*ms/copies);
        }
        fflush(stdout);
    }
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
}
}

int main(int argc, char **argv) try {
    require(argc==2 || argc==4, "usage: prompt_zip seed [key arm]");
    int seed=std::stoi(argv[1]), profile=argc==4 ? std::stoi(argv[3]) : 0;
    require(argc==2 || (profile>0 && profile<arms), "arm");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights w("C:/models/Qwen4-35B-A3B");
    bool matched=false;
    puts("key,n,m,batch,seed,pass,arm,exact,us");
#ifdef PROMPT_FOLD
    for (int batch : {256,240,1536}) {
        if (batch==1536) {
            if (profile) break;
            compare<2048>(w.a.tensors.at("blk.0.ffn_up_shexp.weight"),"blk.0.ffn_up_shexp.weight",batch,seed,profile);
            compare<512>(w.a.tensors.at("blk.0.ffn_down_shexp.weight"),"blk.0.ffn_down_shexp.weight",batch,seed,profile);
            continue;
        }
#else
    for (int batch : {256,240}) {
#endif
        if (profile && batch!=256) break;
#ifdef PROMPT_TAIL
        const string key = "blk.0.hc_attn_down_inject.weight";
        if (!profile || string(argv[2])==key) {
            compare<8192>(w.a.tensors.at(key),key,batch,seed,profile);
            matched = true;
        }
#else
#if defined(RESIDUAL_Q8) || defined(PROMPT_FOLD)
#define RESIDUAL(K,N,P) if (!profile || string(argv[2])==K) { \
            compare<N,P>(w.a.tensors.at(K),K,batch,seed,profile); matched=true; }
        RESIDUAL("blk.0.hc_attn_down_inject.weight",8192,8192)
        RESIDUAL("blk.0.hc_attn_up.weight",256,260)
        RESIDUAL("blk.0.ffn_up_shexp.weight",2048,2048)
        RESIDUAL("blk.0.ffn_down_shexp.weight",512,512)
#undef RESIDUAL
#endif
#define PROBE(K,N) if (!profile || string(argv[2])==K) { \
            compare<N>(w.a.tensors.at(K), K, batch, seed, profile); matched=true; }
        PROBE("blk.0.attn_qkv_gate.weight",2048)
        PROBE("blk.3.attn_q.weight",2048)
        PROBE("blk.0.ssm_out.weight",4096)
#undef PROBE
#endif
    }
    require(matched, "key");
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
