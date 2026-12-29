// Time graph replay with fresh in-place inputs. Restores precede the start
// event and are measured separately. No inference dispatcher is modified.
#include "parity_mixer.cuh"
#include <cuda_profiler_api.h>
#include <chrono>
#include <random>

namespace packed_norm {
constexpr int sets = 4, variants = 3, fence = 32;

struct Buffer {
    F p;
    int size;
    void init(Arena &a, int n) {
        size = n;
        p = a.get<float>(n+fence);
        CHECK(cudaMemset(p,255,(n+fence)*4));
    }
    void poison(cudaStream_t s) const {
        CHECK(cudaMemsetAsync(p,255,size*4,s));
    }
    void snapshot(vector<float> &dest, bool remap=false) const {
        vector<float> host(size+fence);
        CHECK(cudaMemcpy(host.data(),p,host.size()*4,cudaMemcpyDeviceToHost));
        for (int i=size; i<size+fence; ++i) {
            unsigned word;
            memcpy(&word,&host[i],4);
            require(word==~0u,"graph mixer fence");
        }
        size_t first = dest.size();
        dest.resize(first+size);
        for (int i=0; i<size; ++i) {
            int j=i;
            if (remap) {
                int col=i/4%256, t=i/1024*4+i%4;
                int q=t^((col&28)>>2)^((col&30)>>1);
                j=(q/4*256+col)*4+q%4;
            }
            if (!std::isfinite(host[j])) throw std::runtime_error("incomplete graph output");
            dest[first+i]=host[j];
        }
    }
};

struct Slot {
    Buffer res, delta, low, plain, panel, out;
    F savedRes, savedLow;

    void init(Arena &a,int b) {
        res.init(a,b*features);
        delta.init(a,b*width);
        low.init(a,b*260);
        plain.init(a,b*features);
        panel.init(a,b*256);
        out.init(a,b*width);
        savedRes=a.get<float>(res.size);
        savedLow=a.get<float>(low.size);
    }
    void fill(std::mt19937 &rng) {
        auto randomize = [&](F dst,int n) {
            vector<float> h(n);
            for (float &v:h) v=(int(rng()%50001)-25000)/13713.f;
            if (n==res.size) {
                std::fill_n(h.begin(),width,0.f);
                for (int j=width;j<2*width;++j) h[j]*=.00001f;
            }
            CHECK(cudaMemcpy(dst,h.data(),n*4,cudaMemcpyHostToDevice));
        };
        randomize(savedRes,res.size);
        randomize(savedLow,low.size);
        randomize(delta.p,delta.size);
    }
    void restore(cudaStream_t s,bool check,bool inject) {
        CHECK(cudaMemcpyAsync(res.p,savedRes,res.size*4,cudaMemcpyDeviceToDevice,s));
        if (inject)
            CHECK(cudaMemcpyAsync(low.p,savedLow,low.size*4,cudaMemcpyDeviceToDevice,s));
        if (check) {
            if (!inject) low.poison(s);
            plain.poison(s);
            panel.poison(s);
            out.poison(s);
        }
    }
    void run(cudaStream_t s,const WeightsView &w,int b,bool inject,int arm) {
        if (!arm) {
            if (inject) applyInjected(s,b,res.p,delta.p,w.norm,w.down,w.up,plain.p,low.p,panel.p,out.p);
            else applyFolded(s,b,res.p,w.norm,w.down,w.up,plain.p,low.p,panel.p,out.p);
            return;
        }
        auto packed=reinterpret_cast<float4 *>(plain.p);
        auto folded=reinterpret_cast<float4 *>(panel.p);
        if (inject) injectPacked<1><<<b,256,0,s>>>(res.p,delta.p,low.p,w.norm,packed);
        else normalize<false><<<b,256,0,s>>>(res.p,w.norm,packed,nullptr);
        dim3 down(1,b/8,17),up(width/4,b/16);
        if (arm==1) {
            signedDown<<<down,128,0,s>>>(w.down,packed,low.p,panel.p);
            signedUp<<<up,128,0,s>>>(w.up,folded,plain.p,out.p);
        } else {
            parityDown<<<down,128,0,s>>>(w.down,packed,low.p,panel.p);
            parityUp<false><<<up,128,0,s>>>(w.up,folded,plain.p,out.p);
        }
    }
    vector<float> readback(int arm) {
        vector<float> v;
        v.reserve(res.size+delta.size+low.size+plain.size+panel.size+out.size);
        res.snapshot(v);
        delta.snapshot(v);
        low.snapshot(v);
        plain.snapshot(v);
        panel.snapshot(v,arm==2);
        out.snapshot(v);
        return v;
    }
};

void measure(Weights &model,int seed,int b,bool inject,bool profile) {
    Arena a;
    a.alloc(256*MiB);
    Slot slots[sets];
    for (auto &slot:slots) slot.init(a,b);
    WeightsView w[sets];
    loadMixers(model,a,w,inject,!inject);
    CHECK(cudaDeviceSynchronize());
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    cudaGraphExec_t exec[variants];
    double setup[variants];
    for (int arm=0;arm<variants;++arm) {
        using Clock = std::chrono::steady_clock;
        auto start=Clock::now();
        cudaGraph_t graph;
        CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for (int j=0;j<sets;++j) slots[j].run(s,w[j],b,inject,arm);
        CHECK(cudaStreamEndCapture(s,&graph));
        size_t nodes=0;
        CHECK(cudaGraphGetNodes(graph,nullptr,&nodes));
        require(nodes==sets*3,"unexpected graph");
        CHECK(cudaGraphInstantiate(&exec[arm],graph,0));
        CHECK(cudaGraphDestroy(graph));
        setup[arm]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    }
    // Use uncaptured production calls as the oracle for two independent
    // input states. Every execution starts from the same state as its oracle.
    std::mt19937 rng(seed+b+inject*4096);
    size_t exact=0;
    for (int trial=0;trial<2;++trial) {
        for (auto &slot:slots) slot.fill(rng);
        CHECK(cudaDeviceSynchronize());
        vector<float> ref[sets];
        for (int arm=-1;arm<variants;++arm) {
            for (auto &slot:slots) slot.restore(s,true,inject);
            if (arm<0) {
                for (int j=0;j<sets;++j) slots[j].run(s,w[j],b,inject,0);
            } else CHECK(cudaGraphLaunch(exec[arm],s));
            CHECK(cudaStreamSynchronize(s));
            for (int j=0;j<sets;++j) {
                auto data=slots[j].readback(arm);
                if (arm<0) {
                    exact+=data.size();
                    ref[j].swap(data);
                } else require(data.size()==ref[j].size() &&
                    !memcmp(data.data(),ref[j].data(),data.size()*4),"graph mixer mismatch");
            }
        }
    }
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=640*MiB,"graph mixer headroom");
    cudaEvent_t start,ready,end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&ready));
    CHECK(cudaEventCreate(&end));
    constexpr int order[6][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
    if (profile) CHECK(cudaProfilerStart());
    for (int pass=profile?0:-3;pass<(profile?1:30);++pass) {
        for (int pos=0;pos<variants;++pos) {
            int arm=profile?pos:order[(seed+pass)%6][pos];
            CHECK(cudaEventRecord(start,s));
            for (auto &slot:slots) slot.restore(s,false,inject);
            CHECK(cudaEventRecord(ready,s));
            CHECK(cudaGraphLaunch(exec[arm],s));
            CHECK(cudaEventRecord(end,s));
            CHECK(cudaEventSynchronize(end));
            float copy,work;
            CHECK(cudaEventElapsedTime(&copy,start,ready));
            CHECK(cudaEventElapsedTime(&work,ready,end));
            if (pass>=0) printf("%d,%d,%d,%d,%d,%d,%zu,%zu,%.3f,%.6f,%.6f\n",
                seed,b,int(inject),pass,pos,arm,exact,free,setup[arm],copy*1000,work*1000/sets);
        }
    }
    if (profile) CHECK(cudaProfilerStop());
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(ready));
    CHECK(cudaEventDestroy(end));
    for (auto graph:exec) CHECK(cudaGraphExecDestroy(graph));
    CHECK(cudaStreamDestroy(s));
}
}

int main(int argc,char **argv) try {
    require(argc==2 || (argc==3 && string(argv[2])=="profile"),"graph_mixer seed [profile]");
    int seed=std::stoi(argv[1]);
    require(seed>=3 && seed<1000000,"invalid seed");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    puts("seed,batch,inject,pass,position,arm,exact,free_bytes,setup_us,restore_us,mixer_us");
    for (int j=0;j<4;++j) {
        int k=seed%2?j:3-j;
        packed_norm::measure(model,seed,k<2?256:240,k%2,argc==3);
    }
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
