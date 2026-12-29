// Compare key and query reuse with the production selector in the timed interval.
#include "score_panel.cuh"
#include "balanced_order.cuh"
#include <cuda_profiler_api.h>

int main(int argc,char **argv) try {
    require(argc==2,"usage: score_strip check|profile|seed");
    string opt=argv[1];
    bool profile=opt=="profile", test=opt=="check";
    int seed=profile || test ? 0 : std::stoi(opt);
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000ull*1024*1024,"busy GPU");
    Panel{1920,-1}.prepare();
    Panel{262144-batch,-1,65536}.prepare();
    Panel cases[9];
    int idx=0;
    for (int token : {38400,116736,190464}) for (int layer : {3,19,39}) {
        auto &p=cases[idx++];
        p.token=token;
        p.layer=layer;
        p.prepare();
    }
    if (profile || test) {
        if (profile) {
            CHECK(cudaProfilerStart());
            for (auto &p:cases) for (int arm=0;arm<4;arm++) p.launch(arm);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
        }
        puts("token,layer,exact_ids_per_arm");
        for (auto &p:cases) printf("%d,%d,%d\n",p.token,p.layer,count);
        return 0;
    }
    balanced_order::Clocks clocks;
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    puts("seed,token,layer,pass,slot,arm,us,before_mhz,after_mhz");
    // Spread observations over the full capture rather than measuring
    // all repeats of one shape at the initial clock.
    constexpr int reps = 8;
    for (int p=-1;p<24;p++) {
        for (int i=0;i<9;i++) {
            auto &c = cases[seed%2 ? 8-i : i];
            for (int j=0;j<4;j++) {
                int arm = balanced_order::choose(p,j,seed);
                unsigned before = clocks.sm();
                CHECK(cudaEventRecord(begin));
                for (int rep=0;rep<reps;rep++) c.launch(arm);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                unsigned after = clocks.sm();
                float ms;
                CHECK(cudaEventElapsedTime(&ms,begin,end));
                if (p>=0) printf("%d,%d,%d,%d,%d,%d,%.6f,%u,%u\n",seed,c.token,c.layer,p,j,arm,ms*1000/reps,before,after);
            }
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
