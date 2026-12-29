// Compare key and query reuse with the production selector in the timed interval.
#include "../src/index_panel.cuh"
#include "balanced_order.cuh"
#include <cuda_profiler_api.h>
#include <fstream>

namespace {
constexpr int batch=256, width=512, guard=64, count=batch*width;
struct Panel {
    int token, layer, stride=50240;
    Input *in=nullptr;
    float *query=nullptr, *scores=nullptr;
    Cache cache{};
    int *ids=nullptr;
    ~Panel() {
        cudaFree(in);
        cudaFree(query);
        cudaFree(cache.index);
        cudaFree(scores);
        cudaFree(ids);
    }

    template<int K,int T> void score() const {
        indexPanel<16,K,T,0,1><<<dim3(16,batch/T),128>>>(in,query,cache,scores,stride,batch);
    }
    void launch(int arm) const {
        switch (arm) {
            case 0: score<2,2>(); break;
            case 1: score<1,4>(); break;
            case 2: score<2,4>(); break;
            case 3: score<4,2>(); break;
        }
        parallelSelect<512><<<batch,512>>>(in,scores,stride,ids);
    }
    void prepare() {
        const int size=batch*stride+guard;
        CHECK(cudaMalloc(&in,batch*sizeof(Input)));
        CHECK(cudaMalloc(&query,count*sizeof(float)));
        CHECK(cudaMalloc(&cache.index,(token+batch)/4*128*sizeof(half)));
        CHECK(cudaMalloc(&scores,size*sizeof(float)));
        CHECK(cudaMalloc(&ids,(count+guard)*sizeof(int)));
        vector<Input> rows(batch);
        vector<float> q(count);
        vector<half> keys((token+batch)/4*128);
        vector<int> wanted(count+guard,-1), got(count+guard);
        vector<float> ref(size), actual(size);
        memset(ref.data(),255,size*sizeof(float));
        for (int i=0;i<batch;i++) rows[i].pos=token+i;
        if (layer>=0) {
            string path="results/index98/"+std::to_string(token)+"-"+std::to_string(layer)+".bin";
            std::ifstream file(path,std::ios::binary);
            auto read=[&](auto *p,size_t n) {
                file.read(reinterpret_cast<char *>(p),n*sizeof(*p));
                require(file.good(),"truncated sample");
            };
            read(q.data(),q.size());
            read(keys.data(),keys.size());
            read(wanted.data(),count);
            for (int i=0;i<batch;i++) read(ref.data()+i*stride,(token+i+1)/4);
            require(file.peek()==EOF,"extra bytes");
        } else {
            // Zero queries yield exact ties. Include rows that must stay untouched.
            memset(keys.data(),0,keys.size()*sizeof(half));
            for (int i=0;i<batch;i++) {
                int n=(token+i+1)/4;
                if (n<=width) continue;
                memset(ref.data()+i*stride,0,n*sizeof(float));
                for (int j=0;j<width;j++) wanted[i*width+j]=j;
            }
        }
        CHECK(cudaMemcpy(in,rows.data(),batch*sizeof(Input),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(query,q.data(),count*sizeof(float),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(cache.index,keys.data(),keys.size()*sizeof(half),cudaMemcpyHostToDevice));
        for (int arm=0;arm<4;arm++) {
            CHECK(cudaMemset(scores,255,size*sizeof(float)));
            CHECK(cudaMemset(ids,255,(count+guard)*sizeof(int)));
            launch(arm);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(actual.data(),scores,size*sizeof(float),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(got.data(),ids,(count+guard)*sizeof(int),cudaMemcpyDeviceToHost));
            require(!memcmp(ref.data(),actual.data(),size*sizeof(float)),"score or fence mismatch");
            require(wanted==got,"selected block or fence mismatch");
        }
    }
};
}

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
