// Test the actual one- and two-position GDN and QSA paths. Both raw
// and packed activations already exist for the v62 two-position caller.
#include "../src/engine.cuh"
#include "../src/subwarp_q8.cuh"
#include <cuda_profiler_api.h>
#include <random>

namespace {
constexpr int copies = 4, arms = 21;

template<bool QSA,int T>
void probe(Weights &model, int seed, int capture) {
    constexpr int m = QSA ? 8192 : 12288, n = QSA ? 512 : 64;
    constexpr int rows = m + (QSA ? 2*n : n);
    Arena a;
    a.alloc(160*MiB);
    auto tmp = a.get<Byte>(32*MiB);
    B main[copies], beta[copies], value[copies] = {};
    auto load = [&](B *dst, const char *name, int count) {
        auto t = model.a.tensors.at(name);
        require(t.type==Q8 && t.cols==2048 && t.rows==count && t.planes==1, "projection layout");
        CHECK(cudaMemcpy(tmp,t.host,t.bytes,cudaMemcpyHostToDevice));
        for (int i=0; i<copies; ++i) {
            auto bytes = a.get<Byte>(t.bytes);
            packQ8<<<count*2,256>>>(tmp,bytes,count*16);
            dst[i] = bytes;
        }
    };
    if constexpr (QSA) {
        load(main,"blk.3.attn_q.weight",m);
        load(beta,"blk.3.attn_k.weight",n);
        load(value,"blk.3.attn_v.weight",n);
    } else {
        load(main,"blk.0.attn_qkv_gate.weight",m);
        load(beta,"blk.0.ssm_beta_alpha.weight",n);
    }
    std::mt19937 rng(100*seed+T);
    vector<float> input(T*2048), gold(T*rows+96), got(gold.size());
    for (float &v : input)
        v = (int(rng()%20001)-10000)/3911.f;
    F raw = a.get<float>(input.size()), y = a.get<float>(got.size());
    F aux = y + T*m + 32, last = aux + T*n + 32;
    auto packed = a.get<float4>(T*512);
    CHECK(cudaMemcpy(raw,input.data(),input.size()*4,cudaMemcpyHostToDevice));
    if constexpr (T==2)
        packInputs<<<dim3(4,T),128>>>(raw,packed,2048,2048);
    C x = T==1 ? raw : reinterpret_cast<C>(packed);
    auto run = [&](int id, int i) {
        JointInputs p{main[i],beta[i],value[i],y,aux,last};
        switch (id) {
        case 0:
            if constexpr (T==2)
                projectTogether<QSA>(nullptr,p,x,T,packed,true,true);
            else if constexpr (QSA)
                qkvProjection<4><<<576,128>>>(main[i],beta[i],value[i],x,y,aux,last);
            else
                gdnInput<<<3088,128>>>(main[i],beta[i],x,y,aux);
            break;
#define ARM(I,R,U,B,S,D) case I: narrowInput<T,R,U,S,D,QSA><<<rows*32/(B*R),B>>>( \
                    main[i],beta[i],x,y,value[i],aux,last); break
            ARM(1,2,2,128,true,false);
            ARM(2,2,4,128,true,false);
            ARM(3,2,4,128,true,true);
            ARM(4,2,8,128,true,false);
            ARM(5,2,8,128,true,true);
            ARM(6,1,4,128,true,false);
            ARM(7,2,4,256,true,false);
            ARM(8,2,4,256,true,true);
#undef ARM
#define SUB(I,V,U,B,S,D) case I: subwarpInput<QSA,T,V,U,S,D><<<rows*32/(B*V),B>>>(p,raw); break
            SUB( 9,2,2,128,false,false);
            SUB(10,2,4,128,false,false);
            SUB(11,2,4,128,true,false);
            SUB(12,2,4,128,true,true);
            SUB(13,2,8,128,true,false);
            SUB(14,2,8,128,true,true);
            SUB(15,2,4,64,true,false);
            SUB(16,4,2,128,false,false);
            SUB(17,4,2,128,true,false);
            SUB(18,4,2,128,true,true);
            SUB(19,4,4,128,true,false);
            SUB(20,4,4,128,true,true);
#undef SUB
        }
    };
    for (int arm=0; arm<arms; ++arm) {
        CHECK(cudaMemset(y,255,got.size()*4));
        run(arm,0);
        CHECK(cudaMemcpy(got.data(),y,got.size()*4,cudaMemcpyDeviceToHost));
        if (!arm) {
            for (auto part : {std::make_pair(0,T*m), std::make_pair(int(aux-y),T*n),
                              std::make_pair(int(last-y),QSA?T*n:0)}) {
                for (int j=0;j<part.second;++j)
                    require(std::isfinite(got[part.first+j]),"invalid reference");
                for (int j=0;j<32;++j)
                    require(std::isnan(got[part.first+part.second+j]),"reference overrun");
            }
            gold=got;
        } else
            require(!memcmp(gold.data(),got.data(),got.size()*4),"input mismatch");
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
            int arm = (pass+seed)%2 ? arms-1-j : j;
            CHECK(cudaEventRecord(begin));
            for (int k=0;k<64;++k) run(arm,k%copies);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            if (pass>=0)
                printf("%s,%d,%d,%d,%d,%d,%.6f\n",QSA?"qsa":"gdn",T,seed,pass,arm,T*rows,1000*ms/64);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc, char **argv) try {
    require(argc==2 || argc==4,"usage: input_q8 seed [gdn1|gdn2|qsa1|qsa2 arm]");
    int seed = std::stoi(argv[1]);
    int arm = argc==4 ? std::stoi(argv[3]) : 0;
    require(argc==2 || (arm>0 && arm<arms),"invalid probe");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights w("C:/models/Qwen4-35B-A3B");
    puts("key,width,seed,pass,arm,exact,us");
    bool matched = false;
#define TEST(K,A,T) if (!arm || string(argv[2])==K) { probe<A,T>(w,seed,arm); matched=true; }
    TEST("gdn1",false,1)
    TEST("gdn2",false,2)
    TEST("qsa1",true,1)
    TEST("qsa2",true,2)
#undef TEST
    require(matched,"unknown input family");
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
