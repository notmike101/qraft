// Isolated CUDA graph replay. Time through the join, including contention.
// The projection and selector samples are from the same phase but may differ
// in layer and absolute position. There is no cross-branch data dependency.
#include "score_panel.cuh"
#include "replay_products.cuh"
#include "balanced_order.cuh"

namespace {
struct Streams {
    cudaStream_t main, side;
    cudaEvent_t fork, join;
    Streams() {
        CHECK(cudaStreamCreateWithFlags(&main,cudaStreamNonBlocking));
        CHECK(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
        CHECK(cudaEventCreateWithFlags(&join,cudaEventDisableTiming));
    }
    ~Streams() {
        cudaStreamDestroy(main);
        cudaStreamDestroy(side);
        cudaEventDestroy(fork);
        cudaEventDestroy(join);
    }
    void start() {
        CHECK(cudaEventRecord(fork,main));
        CHECK(cudaStreamWaitEvent(side,fork));
    }
    void finish() {
        CHECK(cudaEventRecord(join,side));
        CHECK(cudaStreamWaitEvent(main,join));
    }
};

struct Trial {
    Panel p;
    replay::Product *q;
    cudaGraphExec_t exec[4]{};
    ~Trial() {
        for (auto graph:exec) if (graph) cudaGraphExecDestroy(graph);
    }
    void build(Streams &s,int arm) {
        CHECK(cudaStreamBeginCapture(s.main,cudaStreamCaptureModeGlobal));
        if (arm>=2) s.start();
        auto index=arm==2 ? s.side : s.main;
        indexPanel<16,2,2,0,1><<<dim3(16,128),128,0,index>>>(p.in,p.query,p.cache,p.scores,p.stride,batch);
        if (arm==1) s.start();
        auto select=arm==1 || arm==2 ? s.side : s.main;
        parallelSelect<512><<<batch,512,0,select>>>(p.in,p.scores,p.stride,p.ids);
        auto project=arm==3 ? s.side : s.main;
        zippedPrompt<2048,4,4,16,4,3,false><<<dim3(4,16,128),128,0,project>>>(q->w,q->x,q->y,q->m);
        if (arm) s.finish();
        cudaGraph_t graph;
        CHECK(cudaStreamEndCapture(s.main,&graph));
        CHECK(cudaGraphInstantiate(&exec[arm],graph,0));
        CHECK(cudaGraphDestroy(graph));
    }

    void validate(Streams &s) {
        // prepare() already compared the serial result against the private
        // capture, including causal padding and all output fences.
        const size_t n=batch*p.stride+guard;
        vector<unsigned> scores(n), out(n);
        vector<int> ids(count+guard), selected(count+guard);
        CHECK(cudaMemcpy(scores.data(),p.scores,n*4,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(ids.data(),p.ids,ids.size()*4,cudaMemcpyDeviceToHost));
        for (auto arm: {0,1,2,3}) {
            build(s,arm);
            for (int rep=0;rep<3;rep++) {
                CHECK(cudaMemsetAsync(p.scores,255,n*4,s.main));
                CHECK(cudaMemsetAsync(p.ids,255,ids.size()*4,s.main));
                CHECK(cudaMemsetAsync(q->y,255,(q->ref.size()+64)*4,s.main));
                CHECK(cudaGraphLaunch(exec[arm],s.main));
                CHECK(cudaStreamSynchronize(s.main));
                q->check(false);
                CHECK(cudaMemcpy(out.data(),p.scores,n*4,cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(selected.data(),p.ids,ids.size()*4,cudaMemcpyDeviceToHost));
                require(out==scores && ids==selected,"changed scores, selections or padding");
            }
        }
    }
};
}

int main(int argc,char **argv) try {
    require(argc==2,"usage: join_query check|profile|102|103");
    string mode=argv[1];
    require(mode=="check" || mode=="profile" || mode=="102" || mode=="103","bad mode");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"busy GPU");
    Arena arena;
    arena.alloc(128*MiB);
    Streams s;
    Trial cases[9];
    int phases[]={38400,116736,190464};
    for (int i=0;i<3;i++) {
        auto &q=replay::cases[3*i+2];
        require(q.n==2048 && q.m==8192,"query shape");
        q.load(arena);
        for (int j=0;j<3;j++) {
            auto &t=cases[i*3+j];
            t.p.token=phases[i];
            t.p.layer=j==0 ? 3 : j==1 ? 19 : 39;
            t.p.prepare();
            t.q=&q;
            t.validate(s);
        }
    }
    if (mode=="profile" || mode=="check") {
        if (mode=="profile") {
            CHECK(cudaProfilerStart());
            for (auto &t:cases) for (auto graph:t.exec)
                for (int j=0;j<4;j++) CHECK(cudaGraphLaunch(graph,s.main));
            CHECK(cudaStreamSynchronize(s.main));
            CHECK(cudaProfilerStop());
        }
        puts("score_token,score_layer,query_token,query_layer,exact_ids,exact_floats");
        for (auto &t:cases)
            printf("%d,%d,%d,%d,%d,%zu\n",t.p.token,t.p.layer,t.q->token,t.q->layer,count,t.q->ref.size());
        return 0;
    }
    balanced_order::Clocks clocks;
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    puts("seed,token,layer,query_token,query_layer,pass,slot,arm,us,before_mhz,after_mhz");
    constexpr int reps=12;
    int seed=std::stoi(mode);
    for (int pass=-1;pass<24;pass++) for (int i=0;i<9;i++) {
        auto &t=cases[seed%2 ? 8-i : i];
        for (int slot=0;slot<4;slot++) {
            int arm=balanced_order::choose(pass,slot,seed);
            unsigned before=clocks.sm();
            CHECK(cudaEventRecord(begin,s.main));
            for (int rep=0;rep<reps;rep++) CHECK(cudaGraphLaunch(t.exec[arm],s.main));
            CHECK(cudaEventRecord(end,s.main));
            CHECK(cudaEventSynchronize(end));
            unsigned after=clocks.sm();
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            if (pass>=0) printf("%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%u,%u\n",seed,t.p.token,t.p.layer,
                                t.q->token,t.q->layer,pass,slot,arm,ms*1000/reps,before,after);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
