// Validate the actual Q5_K_M input and packed recurrent projections.
#include <cstring>
#include <fstream>
#include "../src/engine.cuh"

__global__ void checkFive(B w, F y) {
    int i=blockIdx.x*256+threadIdx.x;
    y[i]=embeddingValue(w,i);
}

int main(int argc,char **argv) try {
    require(argc==3,"q5m_check model-root ggml-golden.bin");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=22000*MiB,"busy GPU");
    Weights w(argv[1]);
    std::ifstream golden(argv[2],std::ios::binary);
    Arena a;
    a.alloc(112*MiB);
    auto token=a.get<Byte>(embedBytes);
    auto dst=a.get<float>(2048);
    for (int id : {0,5555,248077,248319}) {
        CHECK(cudaMemcpy(token,w.embed->host+size_t(id)*embedBytes,embedBytes,cudaMemcpyHostToDevice));
        checkFive<<<8,256>>>(token,dst);
        float ref[6144],got[2048];
        CHECK(cudaMemcpy(got,dst,sizeof(got),cudaMemcpyDeviceToHost));
        require(bool(golden.read(reinterpret_cast<char *>(ref),sizeof(ref))),"short golden data");
        for (int j=0;j<2048;++j)
            require(ref[j]==got[j],"ggml Q5_K value mismatch at "+std::to_string(id)+"/"+std::to_string(j));
    }
    require(golden.peek()==EOF,"excess golden data");
    fprintf(stderr,"ggml Q5_K exact=8192\n");
    constexpr int M=12288,N=2048;
    constexpr size_t bytes=M*1680ull;
    auto raw=a.get<Byte>(bytes),packed=a.get<Byte>(bytes),scratch=a.get<Byte>(bytes);
    auto x=a.get<float>(256*N),panel=a.get<float>(256*N);
    auto scalar=a.get<float>(256*M),out=a.get<float>(256*M);
    vector<float> data(256*N),ref(256*M),got(256*M);
    for (int i=0;i<256*N;++i) data[i]=float(((i*193+i/113)%1511)-755)/337.f;
    CHECK(cudaMemcpy(x,data.data(),data.size()*4,cudaMemcpyHostToDevice));
    size_t count=0;
    for (int l : {0,38}) {
        auto &t=w.a.tensors.at("blk."+std::to_string(l)+".attn_qkv_gate.weight");
        require(t.bytes==bytes && t.type==Q6K,"Q6 projection");
        CHECK(cudaMemcpy(raw,t.host,bytes,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(packed,raw,bytes,cudaMemcpyDeviceToDevice));
        dense_six::pack(packed,scratch);
        gemv<Q6K><<<dim3(M/4,256),128>>>(raw,x,scalar,N,M,1680,nullptr,1,false,N);
        CHECK(cudaMemcpy(ref.data(),scalar,ref.size()*4,cudaMemcpyDeviceToHost));
        for (int b : {1,2,3,4,5,6,7,8,15,16,32,240,256}) {
            CHECK(cudaMemset(out,255,got.size()*4));
            dense_six::launch(nullptr,packed,x,out,panel,b);
            CHECK(cudaMemcpy(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost));
            for (int i=0;i<b*M;++i)
                if (ref[i]!=got[i] || !std::isfinite(got[i]))
                    throw std::runtime_error("projection mismatch "+std::to_string(l)+"/"+
                                             std::to_string(b)+"/"+std::to_string(i));
            for (int i=b*M;i<256*M;++i)
                require(std::isnan(got[i]),"wrote beyond requested batch");
            if (b==256) {
                CHECK(cudaMemset(out,255,got.size()*4));
                dense_six::prompt256(nullptr,packed,x,out,panel);
                CHECK(cudaMemcpy(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost));
                require(!std::memcmp(ref.data(),got.data(),got.size()*4),"Q6 prompt tile mismatch");
                count+=size_t(b)*M;
            }
            count+=size_t(b)*M;
        }
    }
    fprintf(stderr,"Q6 scalar and packed exact=%zu\n",count);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
