// Isolate narrow GDN verification using real weights on both ends of the model.
// The producer already emits a panel. Do not charge a separate transpose here.
#include "../src/engine.cuh"
#include "../src/six_verify.cuh"
#include <cstring>

template<int T>
void screen(int layer, B w, C x, float4 *panel, F out, C ref) {
    constexpr int M=dense_six::M, reps=128;
    auto run=[&](int shape) {
        switch (shape) {
        case 0: return dense_six::launch(nullptr,w,x,out,nullptr,T);
        case 1: return dense_six::panel<T,1>(nullptr,w,panel,out);
        case 2: return dense_six::panel<T,2>(nullptr,w,panel,out);
        case 3: return dense_six::panel<T,4>(nullptr,w,panel,out);
        case 4: return dense_six::panel<T,2,2>(nullptr,w,panel,out);
        }
    };
    vector<float> got(9*M);
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int i=0;i<5;++i) {
        CHECK(cudaMemset(out,255,got.size()*4));
        run(i);
        CHECK(cudaMemcpy(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost));
        require(!std::memcmp(ref,got.data(),T*M*4),"projection differs from raw Q6");
        for (int j=T*M;j<9*M;++j) require(std::isnan(got[j]),"tail overwritten");
        for (int j=0;j<12;++j) run(i);
    }
    for (int pass=0;pass<8;++pass) {
        for (int k=0;k<5;++k) {
            int i=pass%2?4-k:k;
            CHECK(cudaEventRecord(start));
            for (int j=0;j<reps;++j) run(i);
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,start,stop));
            printf("%d,%d,%d,%d,%d,%d,%.6f\n",layer,T,pass,i,T*M,reps,1000*ms/reps);
        }
    }
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaEventDestroy(start));
}

int main(int argc,char **argv) try {
    require(argc==2,"q5m_probe model-root");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=22000*MiB,"busy GPU");
    Weights w(argv[1]);
    Arena a;
    a.alloc(72*MiB);
    constexpr int N=2048,M=12288;
    constexpr size_t bytes=M*1680ull;
    auto packed=a.get<Byte>(bytes),scratch=a.get<Byte>(bytes);
    auto x=a.get<float>(8*N),out=a.get<float>(9*M);
    auto panel=reinterpret_cast<float4 *>(a.get<float>(8*N));
    vector<float> data(8*N),ref(8*M);
    for (int i=0;i<8*N;++i) data[i]=float(((i*193+i/113)%1511)-755)/337.f;
    CHECK(cudaMemcpy(x,data.data(),data.size()*4,cudaMemcpyHostToDevice));
    packInputs<<<dim3(4,8),128>>>(x,panel,N,N);
    puts("layer,width,pass,shape,exact_values,repeats,us");
    for (int l : {0,38}) {
        auto &t=w.a.tensors.at("blk."+std::to_string(l)+".attn_qkv_gate.weight");
        require(t.bytes==bytes && t.type==Q6K,"Q6 projection");
        CHECK(cudaMemcpy(packed,t.host,bytes,cudaMemcpyHostToDevice));
        gemv<Q6K><<<dim3(M/4,8),128>>>(packed,x,out,N,M,1680,nullptr,1,false,N);
        CHECK(cudaMemcpy(ref.data(),out,ref.size()*4,cudaMemcpyDeviceToHost));
        dense_six::pack(packed,scratch);
        screen<2>(l,packed,x,panel,out,ref.data());
        screen<3>(l,packed,x,panel,out,ref.data());
        screen<4>(l,packed,x,panel,out,ref.data());
        screen<6>(l,packed,x,panel,out,ref.data());
        screen<8>(l,packed,x,panel,out,ref.data());
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
