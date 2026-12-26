// Actual one- and two-position Gated DeltaNet input products from the agent trace.
// Width one consumes raw FP32. Width two receives the producer's packed float4 rows.
#include "../src/engine.cuh"
#include "../src/subwarp_q8.cuh"
#include <cuda_profiler_api.h>
#include <random>

namespace {
constexpr int mainRows = 12288, betaRows = 64, rows = mainRows + betaRows, cols = 2048;
constexpr int copies = 4, arms = 9;

template<int T>
void probe(Weights &model, int capture) {
    Arena a;
    a.alloc(160*MiB);
    auto tmp = a.get<Byte>(32*MiB);
    B main[copies], beta[copies];
    auto load = [&](B *dst, const char *name, int m) {
        auto t = model.a.tensors.at(name);
        require(t.type==Q8 && t.cols==cols && t.rows==m && t.planes==1, "projection layout");
        CHECK(cudaMemcpy(tmp,t.host,t.bytes,cudaMemcpyHostToDevice));
        for (int i=0; i<copies; ++i) {
            auto bytes = a.get<Byte>(t.bytes);
            packQ8<<<m*2,256>>>(tmp,bytes,m*16);
            dst[i] = bytes;
        }
    };
    load(main,"blk.0.attn_qkv_gate.weight",mainRows);
    load(beta,"blk.0.ssm_beta_alpha.weight",betaRows);
    std::mt19937 rng(5900+T);
    vector<float> input(T*cols), gold(T*rows+32), test(gold.size());
    for (float &v : input)
        v = (int(rng()%20001)-10000)/3911.f;
    F raw = a.get<float>(T*cols), y = a.get<float>(test.size());
    auto packed = a.get<float4>(T*cols/4);
    CHECK(cudaMemcpy(raw,input.data(),input.size()*4,cudaMemcpyHostToDevice));
    if constexpr (T==2)
        packInputs<<<dim3(4,T),128>>>(raw,packed,cols,cols);
    C x = T==1 ? raw : reinterpret_cast<C>(packed);
    auto run = [&](int id, int i) {
        switch (id) {
        case 0:
            if constexpr (T==1)
                gdnInput<<<3088,128>>>(main[i],beta[i],x,y,y+mainRows);
            else
                projectTogether<false>(nullptr,{main[i],beta[i],nullptr,y,y+T*mainRows,nullptr},
                                       x,T,packed,true,true);
            break;
#define ARM(I,R,U,B,S,D) case I: narrowInput<T,R,U,S,D><<<rows*32/(B*R),B>>>(main[i],beta[i],x,y); break
            ARM(1,1,8,128,false,false);
            ARM(2,1,8,128,true,false);
            ARM(3,2,2,128,false,false);
            ARM(4,2,2,128,true,false);
            ARM(5,2,4,128,true,false);
            ARM(6,2,4,64,true,false);
            ARM(7,2,4,128,true,true);
            ARM(8,2,2,128,false,true);
#undef ARM
        }
    };
    for (int arm=0; arm<arms; ++arm) {
        CHECK(cudaMemset(y,255,test.size()*4));
        run(arm,0);
        CHECK(cudaMemcpy(test.data(),y,test.size()*4,cudaMemcpyDeviceToHost));
        if (!arm) {
            for (int k=0;k<T*rows;++k)
                require(std::isfinite(test[k]),"invalid reference");
            gold=test;
        } else
            require(!memcmp(gold.data(),test.data(),test.size()*4),"narrow projection mismatch");
    }
    if (capture) {
        CHECK(cudaProfilerStart());
        run(0,1);
        run(capture,2);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int pass=-1;pass<12;++pass) {
        for (int j=0;j<arms;++j) {
            int arm = pass%2 ? arms-1-j : j;
            CHECK(cudaEventRecord(begin));
            for (int k=0;k<64;++k) run(arm,k%copies);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            if (pass>=0)
                printf("%d,%d,%d,%d,%.6f\n",T,pass,arm,T*rows,1000*ms/64);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc, char **argv) try {
    require(argc==1 || argc==3,"usage: narrow_input [width arm]");
    int w = argc==3 ? std::stoi(argv[1]) : 0;
    int arm = argc==3 ? std::stoi(argv[2]) : 0;
    require(argc==1 || ((w==1 || w==2) && arm>0 && arm<arms),"invalid probe");
    Weights model("C:/models/Qwen4-35B-A3B");
    puts("width,pass,arm,exact,us");
    if (w!=2) probe<1>(model,arm);
    if (w!=1) probe<2>(model,arm);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
