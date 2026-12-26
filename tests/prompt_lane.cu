// Exact Q8 projections for full prompt chunks. Retain activation * scale
// before multiplying by the integer, including the reference reduction tree.
#include "../src/engine.cuh"
#include <cuda_profiler_api.h>
#include <array>
#include <random>

#include "prompt_lane.cuh"
void check(Tensor t,int batch,bool profile) {
    int m=t.rows,n=t.cols;
    require(n==2048 && (m==12288 || m==8192) && t.type==Q8 && (batch==256 || batch==240),"shape");
    Arena arena;
    arena.alloc(160*MiB);
    Byte *raw=arena.get<Byte>(t.bytes);
    Byte *packed[4];
    CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
    for (auto &p:packed) {
        p=arena.get<Byte>(t.bytes);
        packQ8<<<n*m/1024,256>>>(raw,p,n*m/128);
    }
    F x=arena.get<float>(batch*n),y=arena.get<float>(batch*m);
    vector<float> input(batch*n),gold(batch*m),test(batch*m);
    std::mt19937 gen(7330);
    for(float &v:input) v=(int(gen()%41673)-20379)/13777.f;
    CHECK(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
    prefill.packed=prefill.stripes=prefill.square=prefill.denseScatter=prefill.batchQ8=true;
    F vec=arena.get<float>(batch*n);
    constexpr int count=17;
    auto run=[&](int arm,int copy) {
        t.gpu=packed[copy%4];
        if (!arm) {
            prefill.staticQ8=true;
            linear(nullptr,t,x,y,batch);
            return;
        }
        if(arm>8) packInputs<<<dim3(4,batch),128>>>(x,(float4 *)vec,2048,2048);
#define TILE(R,T,S,L,V,O) promptLane<R,T,S,L,V,O><<<dim3(m/(4*R),batch/T),128>>>(t.gpu,V?vec:x,y,m)
#define TRY(I,R,T,S,L,O) case I: TILE(R,T,S,L,false,O); break; case I+8: TILE(R,T,S,L,true,O); break
        switch(arm) {
            TRY(1,4,16,4,4,false);
            TRY(2,4,16,4,3,true);
            TRY(3,8,8,8,4,false);
            TRY(4,8,8,8,3,true);
            TRY(5,8,8,4,4,false);
            TRY(6,8,8,4,3,false);
            TRY(7,4,8,4,6,true);
            TRY(8,8,4,8,6,false);
        }
#undef TRY
#undef TILE
    };
    run(0,0);
    CHECK(cudaMemcpy(gold.data(),y,gold.size()*4,cudaMemcpyDeviceToHost));
    for(int i=1;i<4;i++) laneInPlace<<<m*n/1024,64>>>(packed[i]);
    for(float x:gold) require(std::isfinite(x),"nonfinite output");
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    for(int pass=0;pass<8;pass++) for(int j=0;j<count;j++){
        int arm=pass%2?count-1-j:j;
        if(!pass){
            CHECK(cudaMemset(y,255,test.size()*4));
            run(arm,arm?1:0);
            CHECK(cudaMemcpy(test.data(),y,test.size()*4,cudaMemcpyDeviceToHost));
            require(!memcmp(gold.data(),test.data(),gold.size()*4),"inexact prefill");
        }
        CHECK(cudaEventRecord(a));
        for(int k=0;k<8;k++) run(arm,arm?1+k%3:0);
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,a,b));
        printf("%d,%d,%zu,%d,%d,%.3f\n",m,batch,test.size(),pass,arm,ms*125);
    }
    fflush(stdout);
    if(profile) {
        CHECK(cudaProfilerStart());
        run(0,0);
        run(3,1);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
    }
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
}
int main(int argc,char**) try {
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>20000ull*MiB,"busy GPU");
    Weights model("C:/models/Qwen4-35B-A3B");
    puts("rows,batch,exact,pass,arm,us");
    for(auto key:{"blk.0.attn_qkv_gate.weight","blk.3.attn_q.weight"})
        for(int b:{256,240}) {
            check(model.a.tensors.at(key),b,argc>1);
            if(argc>1) return 0;
        }
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}

