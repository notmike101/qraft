#pragma once
#include "../src/engine.cuh"
#include <cuda_profiler_api.h>
#include <random>

namespace packed_norm {
constexpr int arms = 4, count = 4, guard = 32;
struct WeightsView { B down, up; C norm; };
struct ScratchView { F x, plain, panel, low, gate, y; };

void mixer(int arm, const WeightsView &w, ScratchView a, int b);
bool packedInput(int arm);
bool writesGate(int arm);

void measure(Weights &model, int seed, int b, bool capture) {
    Arena arena;
    arena.alloc(192*MiB);
    auto raw = arena.get<Byte>(3*MiB);
    WeightsView w[count];
    for (int j=0;j<count;++j) {
        string prefix = "blk."+std::to_string(j*13)+(j%2 ? ".hc_ffn_" : ".hc_attn_");
        auto weight = [&](string key,int n,int m) {
            auto t = model.a.tensors.at(prefix+key+".weight");
            require(t.type==Q8 && t.rows==m && t.cols==n && t.bytes==size_t(n*m/32)*34,"Q8 shape");
            auto dst = arena.get<Byte>(t.bytes);
            CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
            packQ8<<<n*m/1024,256>>>(raw,dst,n*m/128);
            return dst;
        };
        auto t = model.a.tensors.at(prefix+"norm.weight");
        require(t.bytes==features*4 && t.type==F32,"norm shape");
        F f = arena.get<float>(features);
        CHECK(cudaMemcpy(f,t.host,t.bytes,cudaMemcpyHostToDevice));
        w[j] = {weight("down_inject",8192,260),weight("up",256,8192),f};
    }
    int n = b*features;
    auto buf = [&](int elements) { return arena.get<float>(elements+guard); };
    ScratchView a{buf(n),buf(n),buf(n),buf(b*260),buf(n),buf(b*width)};
    vector<float> x(n);
    std::mt19937 random(seed+b);
    for (auto &v : x) v = (int(random()%50001)-25000)/13713.f;
    // Include zero branches and nonuniform magnitudes in every run.
    std::fill_n(x.begin(),width,0.f);
    for (int i=width;i<width*2;++i) x[i] *= .00001f;
    CHECK(cudaMemcpy(a.x,x.data(),n*4,cudaMemcpyHostToDevice));
    int lengths[] = {n,n,b*260,n,b*width};
    F ptr[] = {a.plain,a.panel,a.low,a.gate,a.y};
    for (int j=0;j<count;++j) {
        vector<float> reference;
        for (int arm=0;arm<arms;++arm) {
            for (int k=0;k<5;++k) CHECK(cudaMemset(ptr[k],255,(lengths[k]+guard)*4));
            mixer(arm,w[j],a,b);
            vector<float> out;
            for (int k=0;k<5;++k) {
                int size = lengths[k];
                vector<float> got(size+guard);
                CHECK(cudaMemcpy(got.data(),ptr[k],got.size()*4,cudaMemcpyDeviceToHost));
                for (int t=size;t<size+guard;++t) {
                    unsigned word;
                    memcpy(&word,&got[t],4);
                    require(word==~0u,"mixer fence");
                }
                if (k==3 && !writesGate(arm)) {
                    for (int i=0; i<size; ++i) {
                        unsigned word;
                        memcpy(&word,&got[i],4);
                        require(word==~0u,"unexpected gate write");
                    }
                    continue;
                }
                if (k==1) continue; // transient product scratch
                for (int i=0;i<size;++i) {
                    int idx = k==0 && packedInput(arm) ? (i/features/4*features+i%features)*4+i/features%4 : i;
                    require(std::isfinite(got[idx]),"missing mixer output");
                    out.push_back(got[idx]);
                }
            }
            if (!arm) reference.swap(out);
            else if (writesGate(arm)) {
                require(reference.size()==out.size() && !memcmp(reference.data(),out.data(),out.size()*4),
                        "mixer mismatch");
            } else {
                size_t prefix = n+b*260;
                require(reference.size()==out.size()+n &&
                        !memcmp(reference.data(),out.data(),prefix*4) &&
                        !memcmp(reference.data()+prefix+n,out.data()+prefix,b*width*4),"combined mixer mismatch");
            }
        }
    }
    if (capture) {
        CHECK(cudaProfilerStart());
        for (int i=0;i<arms;++i) mixer(i,w[0],a,b);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int pass=-2;pass<20;++pass) {
        for (int i=0;i<arms;++i) {
            int arm = (seed+pass)%2 ? arms-1-i : i;
            CHECK(cudaEventRecord(begin));
            for (int rep=0;rep<8;++rep) mixer(arm,w[rep%count],a,b);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            if (pass>=0)
                printf("%d,%d,%d,%d,%d,%d,%.6f\n",seed,b,pass,arm,i,b*((1+int(writesGate(arm)))*features+260+width),ms/8);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc, char **argv) try {
    require(argc==2 || (argc==3 && string(argv[2])=="profile"),"usage: mixer probe seed [profile]");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    int seed = std::stoi(argv[1]);
    puts("seed,batch,pass,arm,order,exact,ms");
    packed_norm::measure(model,seed,256,argc==3);
    if (argc==2) packed_norm::measure(model,seed,240,false);
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
