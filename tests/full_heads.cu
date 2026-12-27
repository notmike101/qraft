#include "full_heads.cuh"
#include <cuda_profiler_api.h>
#include <numeric>
#include <random>

namespace {
constexpr int arms = 13, chunks = 33, ctx = 192574, fence = 32;
void compare(int batch, int seed, bool clustered, int probe) {
    // Preserve the original pitch. The final incomplete split stays
    // untouched in both grids and serves as an extra per-head guard.
    Arena arena;
    arena.alloc(576*MiB);
    Cache cache{arena.get<half>(ctx*1024),nullptr,nullptr};
    auto positions = arena.get<Input>(batch);
    auto ids = arena.get<int>(batch*512);
    auto q = arena.get<float>(batch*8192);
    int size = batch*16*chunks*258;
    auto out = arena.get<float>(size+fence);
    std::mt19937 rng(seed+batch);
    vector<Input> tokens(batch);
    vector<float> queries(batch*8192);
    vector<int> selected(batch*512), choices((ctx-256)/4);
    std::iota(choices.begin(),choices.end(),0);
    for (int t=0;t<batch;++t) {
        tokens[t].pos = ctx-256+t;
        if (clustered) {
            // Half the blocks are recent and shared. The rest change.
            std::shuffle(choices.begin(),choices.end()-256,rng);
            std::copy_n(choices.begin(),256,selected.begin()+512*t);
            std::copy_n(choices.end()-256,256,selected.begin()+512*t+256);
        } else {
            std::shuffle(choices.begin(),choices.end(),rng);
            std::copy_n(choices.begin(),512,selected.begin()+512*t);
        }
        std::sort(selected.begin()+512*t,selected.begin()+512*(t+1));
    }
    for (auto &v:queries)
        v=(int(rng()%32769)-16384)/8192.f;
    vector<half> kv(4096*1024);
    for (auto &v:kv)
        v=__float2half((int(rng()%65537)-32768)/16384.f);
    for (int p=0;p<ctx;p+=4096)
        CHECK(cudaMemcpy(cache.kv+1024*p,kv.data(),std::min(ctx-p,4096)*2048,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(positions,tokens.data(),batch*sizeof(Input),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ids,selected.data(),batch*512*4,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(q,queries.data(),batch*8192*4,cudaMemcpyHostToDevice));
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto launch = [&](int arm) {
        using attention_test::eightSplit;
        switch (arm) {
        case 0:
            return attendTile<4,false,16,1><<<dim3(32,4,batch),256,0,stream>>>(positions,q,cache,ids,out,chunks);
#define HEADS(I,U,V,T,B) \
        case I: return eightSplit<U,V,T,B><<<dim3(32,2,batch),256,0,stream>>>(q,cache.kv,ids,out,chunks)
            HEADS(1,2,false,false,2);
            HEADS(2,4,false,false,2);
            HEADS(3,8,false,false,2);
            HEADS(4,16,false,false,2);
            HEADS(5,4,true,false,2);
            HEADS(6,16,true,false,2);
            HEADS(7,2,false,true,2);
            HEADS(8,4,false,true,2);
            HEADS(9,8,false,true,2);
            HEADS(10,16,false,true,2);
            HEADS(11,4,true,true,2);
            HEADS(12,16,true,true,2);
#undef HEADS
        default: throw std::runtime_error("unknown head arm");
        }
    };
    vector<float> ref(size+fence), got(ref.size());
    for (int arm=0;arm<arms;++arm) {
        if (probe && arm && arm!=probe)
            continue;
        CHECK(cudaMemsetAsync(out,255,got.size()*4,stream));
        launch(arm);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost));
        if (!arm) {
            for (int j=0;j<size+fence;++j) {
                bool untouched=j>=size || j/258%chunks==32;
                require(untouched ? std::isnan(got[j]) : std::isfinite(got[j]),"sparse reference guard");
            }
            ref=got;
        } else
            require(!memcmp(ref.data(),got.data(),ref.size()*4),"eight-head partial mismatch");
    }
    if (probe) {
        CHECK(cudaProfilerStart());
        launch(0);
        launch(probe);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaProfilerStop());
        CHECK(cudaStreamDestroy(stream));
        return;
    }
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    cudaGraphExec_t graphs[arms];
    int reps=batch>8 ? 3 : 96;
    for (int arm=0;arm<arms;++arm) {
        cudaGraph_t g;
        CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for (int k=0;k<reps;++k)
            launch(arm);
        CHECK(cudaStreamEndCapture(stream,&g));
        CHECK(cudaGraphInstantiate(&graphs[arm],g,0));
        CHECK(cudaGraphDestroy(g));
        CHECK(cudaGraphLaunch(graphs[arm],stream));
    }
    CHECK(cudaStreamSynchronize(stream));
    for (int pass=0;pass<8;++pass)
        for (int step=0;step<arms;++step) {
            int arm=(pass+seed)%2 ? arms-1-step : step;
            CHECK(cudaEventRecord(a,stream));
            CHECK(cudaGraphLaunch(graphs[arm],stream));
            CHECK(cudaEventRecord(b,stream));
            CHECK(cudaEventSynchronize(b));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,a,b));
            printf("%d,%d,%d,%d,%d,%d,%.6f\n",seed,batch,int(clustered),pass,arm,batch*16*32*258,1000*ms/reps);
        }
    fflush(stdout);
    for (auto graph:graphs)
        CHECK(cudaGraphExecDestroy(graph));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    CHECK(cudaStreamDestroy(stream));
}
}

int main(int argc,char **argv) try {
    require(argc==2 || argc==4,"usage: full_heads seed [batch arm]");
    int seed=std::stoi(argv[1]);
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    puts("seed,batch,clustered,pass,arm,exact,us");
    if (argc==4) {
        int batch=std::stoi(argv[2]), arm=std::stoi(argv[3]);
        require(batch>0 && batch<=256 && arm>0 && arm<arms,"invalid probe");
        compare(batch,seed,false,arm);
    } else {
        for (int batch : {256,240,1,2,4,8})
            for (bool cluster : {false,true})
                compare(batch,seed,cluster,0);
    }
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
