#include "../src/engine.cuh"
#include "../src/split_output.cuh"
#include <cuda_profiler_api.h>
#include <random>

// Four weight planes exceed the L2 cache. Include the actual input pack
// and all writes. Compare each plane against the v40 dispatch.
template<int T>
void measure(Weights &model, const string &key, bool profile) {
    auto matrix=model.a.tensors.at(key);
    require(matrix.type==Q8 && matrix.cols==4096 && matrix.rows==2048,"output shape");
    Arena mem;
    mem.alloc(64*MiB);
    auto raw=mem.get<Byte>(matrix.bytes);
    CHECK(cudaMemcpy(raw,matrix.host,matrix.bytes,cudaMemcpyHostToDevice));
    Byte *packed[4];
    for(auto &p:packed) {
        p=mem.get<Byte>(matrix.bytes);
        packQ8<<<8192,256>>>(raw,p,2048*32);
    }
    auto x=mem.get<float>(4096*T),y=mem.get<float>(2048*T);
    auto buf=mem.get<float4>(1024*T);
    std::mt19937 rng(9145+T);
    vector<float> a(T*4096),ref(T*2048),got(T*2048);
    for(auto &v:a) v=float(int(rng()%88293)-42019)/19937.f;
    CHECK(cudaMemcpy(x,a.data(),a.size()*4,cudaMemcpyHostToDevice));
    prefill.verifyScratch=buf;
    prefill.packed=prefill.panels=true;
    constexpr int count=19;
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    CHECK(cudaDeviceSynchronize());
    auto run=[&](int id,int index) {
        auto p=packed[index%4];
        constexpr int H=T==1?1:T==3?1:T/2;
        switch(id) {
            case 0:
                if constexpr(T==1) outputProjection<<<512,128,0,s>>>(p,x,y);
                else {
                    matrix.gpu=p;
                    linear(s,matrix,x,y,T);
                }
                break;
#define ARM(I,R,P,U,B,M) case I: launchOutput<T,R,P,U,B,M>(s,p,x,y,buf); break
            ARM(1,1,T,4,128,0); ARM(2,1,T,8,128,0); ARM(3,1,T,4,64,0);
            ARM(4,2,T,2,128,0); ARM(5,2,T,4,128,0); ARM(6,2,T,2,64,0);
            ARM(7,2,T,4,64,0); ARM(8,4,T,1,64,0); ARM(9,4,T,2,128,0);
            ARM(10,1,H,4,128,0); ARM(11,2,H,2,128,0); ARM(12,2,H,4,128,0);
            ARM(13,2,H,2,64,0); ARM(14,4,H,2,128,0);
            ARM(15,1,T,4,128,1); ARM(16,2,T,2,128,1); ARM(17,2,T,4,64,1);
            ARM(18,4,T,1,64,1);
#undef ARM
        }
    };
    for(int id=0;id<count;id++) for(int i=0;i<4;i++) {
        CHECK(cudaMemsetAsync(y,255,got.size()*4,s));
        run(id,i);
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaMemcpy(got.data(),y,got.size()*4,cudaMemcpyDeviceToHost));
        if(!id && !i) {
            ref=got;
            for(auto v:ref) require(std::isfinite(v),"reference");
        }
        require(!memcmp(ref.data(),got.data(),got.size()*4),"output mismatch");
    }
    if(profile) {
        CHECK(cudaProfilerStart());
        for(int id=0;id<count;id++) run(id,id);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        CHECK(cudaStreamDestroy(s));
        return;
    }
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    cudaGraphExec_t graphs[count]={};
    for(int id=0;id<count;id++) {
        cudaGraph_t g;
        CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<16;i++) run(id,i);
        CHECK(cudaStreamEndCapture(s,&g));
        CHECK(cudaGraphInstantiate(&graphs[id],g,0));
        CHECK(cudaGraphDestroy(g));
        CHECK(cudaGraphLaunch(graphs[id],s));
        CHECK(cudaStreamSynchronize(s));
    }
    for(int pass=0;pass<10;pass++) for(int j=0;j<count;j++) {
        int id=pass%2?count-1-j:j;
        CHECK(cudaEventRecord(start,s));
        for(int i=0;i<4;i++) CHECK(cudaGraphLaunch(graphs[id],s));
        CHECK(cudaEventRecord(stop,s)); CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,start,stop));
        printf("%s,%d,%d,%d,%zu,%.5f\n",key.c_str(),T,id,pass,got.size(),ms*1000/64);
    }
    for(auto g:graphs) CHECK(cudaGraphExecDestroy(g));
    CHECK(cudaStreamDestroy(s));
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
}
int main(int argc,char **argv) try {
    Weights model("C:/models/Qwen4-35B-A3B");
    if(argc==2 && string(argv[1])=="--profile") {
        measure<8>(model,"blk.0.ssm_out.weight",true);
        return 0;
    }
    require(argc==1,"expected --profile or no arguments");
    for(auto key:{"blk.0.ssm_out.weight","blk.3.attn_output.weight"}) {
        measure<1>(model,key,false); measure<2>(model,key,false); measure<3>(model,key,false);
        measure<4>(model,key,false); measure<6>(model,key,false); measure<8>(model,key,false);
    }
} catch(const std::exception &err) {
    fprintf(stderr,"%s\n",err.what());
    return 1;
}
