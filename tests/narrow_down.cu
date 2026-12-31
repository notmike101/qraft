// Replay actual width-two and width-three expert sets with seeded activations.
// No demand fills, gate products, token sampling or prompt state.
#include "../src/engine.cuh"
#include "../src/host_pack.h"
#include <cuda_profiler_api.h>
#include <fstream>
#include <random>

namespace {
constexpr int layers=40, samples=4, calls=layers*samples, arms=5;
constexpr int sharedBytes=1114112, expertBytes=860160, words=3*9*2048+64;
struct Panel {
    Bank bank;
    B shared;
    C x;
    F out;
    const int *ids, *peer;
};
void launch(int arm,int b,const Panel &p,cudaStream_t s) {
    auto dense=p.out+b*8*2048;
    if (!arm)
        return launchPanelDown(s,p.bank,p.shared,p.x,p.out,dense,p.ids,p.peer,b);
#define NARROW(A,K) case A: \
    if (b==2) panelDown<Q6K,K,14,2,1,4,-1><<<dim3(128,17),128,0,s>>>(ARGS); \
    else panelDown<Q6K,K,14,4,1,4,1><<<dim3(128,25),128,0,s>>>(ARGS); break
#define ARGS p.bank,p.shared,p.x,p.out,dense,p.ids,p.peer,8*b
    switch(arm) {
        NARROW(1,5);
        NARROW(2,6);
        NARROW(3,7);
        NARROW(4,8);
    default: throw std::runtime_error("arm");
    }
#undef ARGS
#undef NARROW
}
}

int main(int argc,char **argv) try {
    require(argc==4 || argc==5,"narrow_down root panels.bin seed [profile arm]");
    int profile=argc==5 ? std::stoi(argv[4]) : 0;
    require(profile>=0 && profile<arms,"profile arm");
    std::ifstream in(argv[2],std::ios::binary);
    std::mt19937 rng(std::stoul(argv[3]));
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=22000*MiB,"busy GPU");
    Weights model(argv[1]);
    Arena mem;
    mem.alloc(9000ull*MiB);
    auto raw=mem.get<Byte>(sharedBytes);
    Panel panels[calls]={};
    vector<Byte> packed(256*expertBytes);
    for (int l=0;l<layers;++l) {
        string prefix="blk."+std::to_string(l)+".ffn_down_";
        auto &w=model.a.tensors.at(prefix+"exps.weight");
        auto &sh=model.a.tensors.at(prefix+"shexp.weight");
        require(w.type==Q6K && w.bytes==packed.size() && sh.type==Q8 && sh.bytes==sharedBytes,"weights");
        Byte *base=mem.get<Byte>(packed.size()), *shared=mem.get<Byte>(sharedBytes);
        packSignedSix(packed.data(),w.host,w.bytes/6720);
        CHECK(cudaMemcpy(base,packed.data(),w.bytes,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(raw,sh.host,sharedBytes,cudaMemcpyHostToDevice));
        packQ8<<<1024,256>>>(raw,shared,8192);
        for (int i=l;i<calls;i+=layers) {
            panels[i].bank={nullptr,base,0,expertBytes,256};
            panels[i].shared=shared;
        }
    }
    auto dst=mem.get<float>(calls*words), x=mem.get<float>(calls*3*9216);
    auto ids=mem.get<int>(calls*48);
    vector<float> data(calls*3*9216), ref(calls*words), got(ref.size());
    for (auto &v:data) v=(int(rng()%32749)-16374)/8011.f;
    CHECK(cudaMemcpy(x,data.data(),data.size()*4,cudaMemcpyHostToDevice));
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    puts("case_id,width,pass,arm,us,free_bytes");
    for (int c:{0,1}) for (int b:{2,3}) {
        vector<int> index(calls*48);
        require(bool(in.read(reinterpret_cast<char *>(index.data()),index.size()*4)),"short route panel");
        for (int i=0;i<calls;++i) {
            auto &p=panels[i];
            p.x=x+i*3*9216;
            p.out=dst+i*words;
            p.ids=ids+i*48;
            p.peer=p.ids+24;
            int *h=index.data()+i*48;
            bool used[3][256]={};
            for (int j=0;j<8*b;++j) {
                int e=h[j];
                require(e>=0 && e<256 && !used[j/8][e],"top-8 IDs");
                used[j/8][e]=true;
                int match[3],n=0;
                for (int k=0;k<8*b;++k)
                    if (h[k]==e) { require(n<3,"excess occurrence"); match[n++]=k; }
                int code=match[0]!=j ? -1 : n==1 ? j : n==2 ? match[1] : match[1]|(match[2]*0x10100);
                require(h[24+j]==code,"peer mismatch");
            }
        }
        CHECK(cudaMemcpy(ids,index.data(),index.size()*4,cudaMemcpyHostToDevice));
        cudaGraphExec_t graph[arms]={};
        CHECK(cudaMemGetInfo(&free,&total));
        require(free>=640*MiB,"memory guard");
        for (int a=0;a<arms;++a) {
            cudaGraph_t g;
            CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            for (const auto &p:panels) launch(a,b,p,s);
            CHECK(cudaStreamEndCapture(s,&g));
            CHECK(cudaGraphInstantiate(&graph[a],g,0));
            CHECK(cudaGraphDestroy(g));
            CHECK(cudaMemsetAsync(dst,255,got.size()*4,s));
            CHECK(cudaGraphLaunch(graph[a],s));
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(got.data(),dst,got.size()*4,cudaMemcpyDeviceToHost));
            if (!a) {
                ref=got;
                for (int i=0;i<calls;++i)
                    for (int j=0;j<words;++j) {
                        float v=got[i*words+j];
                        require(j<b*9*2048 ? std::isfinite(v) : std::isnan(v),"missing output or guard");
                    }
            } else require(!memcmp(got.data(),ref.data(),got.size()*4),"down projection mismatch");
        }
        if (profile && c==1) {
            CHECK(cudaProfilerStart());
            for (int a:{0,profile}) launch(a,b,panels[23],s);
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaProfilerStop());
        }
        if (!profile) for (int pass=-2;pass<12;++pass) for (int order=0;order<arms;++order) {
            int a=(pass&1)?arms-1-order:order;
            CHECK(cudaEventRecord(start,s));
            for (int rep=0;rep<3;++rep) CHECK(cudaGraphLaunch(graph[a],s));
            CHECK(cudaEventRecord(stop,s));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,start,stop));
            if (pass>=0) printf("%d,%d,%d,%d,%.6f,%zu\n",c,b,pass,a,ms*1000./(3*calls),free);
        }
        for (auto g:graph) CHECK(cudaGraphExecDestroy(g));
    }
    require(in.peek()==EOF,"extra routes");
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
