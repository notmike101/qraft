// Compare exact Q8 products on model activations packed by zipPositions<4>.
#include "replay_products.cuh"
#include "balanced_order.cuh"

#ifdef QRAFT_BYTE_Q8
#include "byte_q8.cuh"
#elif defined(QRAFT_PROMPT_CACHE)
#include "prompt_cache.cuh"
#elif defined(QRAFT_UNROLL_Q8)
#include "unroll_q8.cuh"
#endif

namespace {
#ifdef QRAFT_BYTE_Q8
using byte_q8::run;
#elif defined(QRAFT_PROMPT_CACHE)
using prompt_cache::run;
#elif defined(QRAFT_UNROLL_Q8)
using unroll_q8::run;
#elif defined(QRAFT_LOOP_PAIR)
// Mapping even slots of the Williams design's arm IDs to the control
// and odd IDs to the candidate gives ABBA and BAAB within each panel.
template<int N> void run(const replay::Product &p,int arm) {
    if (!(arm & 1)) return p.launch();
    dim3 grid(4,16,p.m/64);
    zippedPrompt<N,4,4,16,8,4,false><<<grid,128>>>(p.w,p.x,p.y,p.m);
}
#else
template<int N,int R,int U,int Blocks>
void span(const replay::Product &p) {
    // A warp covers R outputs and 32 positions. Keep the output panel
    // 64 rows wide and only launch on complete 256-position batches.
    dim3 grid(16/R,8,p.m/64);
    zippedPrompt<N,4,R,32,U,Blocks,false><<<grid,128>>>(p.w,p.x,p.y,p.m);
}

template<int N> void run(const replay::Product &p,int arm) {
    switch (arm) {
        case 0: p.launch(); break;
        case 1: span<N,2,4,3>(p); break;
        case 2: span<N,2,2,2>(p); break;
        case 3: span<N,4,2,2>(p); break;
    }
}

#endif
void launch(const replay::Product &p,int arm) {
    if (p.n==2048) run<2048>(p,arm);
    else run<4096>(p,arm);
}
}

int main(int argc,char **argv) try {
#ifdef QRAFT_BYTE_Q8
    require(argc==2,"usage: byte probe check|packed|profile|seed");
#else
    require(argc==2,"usage: span_q8 check|profile|seed");
#endif
    string opt = argv[1];
    bool profile = opt=="profile", test = opt=="check";
#ifdef QRAFT_BYTE_Q8
    if (opt=="packed") test = true;
#endif
    int seed = profile || test ? 0 : std::stoi(opt);
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"busy GPU");
    Arena arena;
    arena.alloc(512*MiB);
#ifdef QRAFT_BYTE_Q8
    byte_q8::check(arena);
#endif
    auto &cases = replay::cases;
    for (auto &p : cases) p.load(arena);
#ifdef QRAFT_BYTE_Q8
    if (opt=="packed") {
        F src = arena.get<float>(4096*256), panel = arena.get<float>(4096*256+64);
        puts("token,layer,inputs,outputs,batch,packed,exact");
        for (auto &p : cases) byte_q8::checkPacked(p,src,panel);
        return 0;
    }
#endif
    for (auto &p : cases) {
        for (int arm=0;arm<4;arm++) {
            CHECK(cudaMemset(p.y,255,(p.ref.size()+64)*sizeof(float)));
            launch(p,arm);
            CHECK(cudaGetLastError());
            p.check(false);
        }
    }
    if (profile || test) {
        if (profile) {
            CHECK(cudaProfilerStart());
            for (auto &p:cases) for (int arm=0;arm<4;arm++) launch(p,arm);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
        }
        puts("token,layer,inputs,outputs,exact_per_arm");
        for (auto &p:cases) p.check();
        return 0;
    }
    balanced_order::Clocks clocks;
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    puts("seed,token,layer,inputs,outputs,exact,pass,slot,arm,us,before_mhz,after_mhz");
    // Spread observations over the full capture rather than measuring
    // all repeats of one shape at the initial clock.
    constexpr int reps = 12;
    for (int p=-1;p<24;p++) {
        for (int i=0;i<9;i++) {
            auto &c = cases[seed%2 ? 8-i : i];
            for (int j=0;j<4;j++) {
                int arm = balanced_order::choose(p,j,seed);
                unsigned before = clocks.sm();
                CHECK(cudaEventRecord(begin));
                for (int rep=0;rep<reps;rep++) launch(c,arm);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                unsigned after = clocks.sm();
                float ms;
                CHECK(cudaEventElapsedTime(&ms,begin,end));
                if (p>=0) printf("%d,%d,%d,%d,%d,%zu,%d,%d,%d,%.6f,%u,%u\n",seed,c.token,c.layer,c.n,c.m,
                                 c.ref.size(),p,j,arm,ms*1000/reps,before,after);
            }
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
