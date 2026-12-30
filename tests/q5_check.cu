#include <fstream>
// Engine-format smoke test. No inference, draft, or cached state.
#include "../src/engine.cuh"

__global__ void checkEmbeddings(B tokens, B ple, B head, F dst) {
    int i = blockIdx.x*256 + threadIdx.x;
    dst[i] = embeddingValue(tokens,i);
    dst[2048+i] = pleValue(ple,i);
    dst[4096+i] = rawQ8(head,i);
}

#ifdef QRAFT_DYNAMIC5S
__global__ void checkXS(B row, F dst) {
    int i = blockIdx.x * 256 + threadIdx.x;
    dst[i] = iqXsWeight(row + blockIdx.x * 136, threadIdx.x / 32, threadIdx.x % 32);
}
#endif
int main(int argc, char **argv) try {
    require(argc == 3, "q5_check model-root ggml-golden.bin");
    Weights w(argv[1]);
    std::ifstream golden(argv[2], std::ios::binary);
    require(bool(golden), "golden samples");
    Arena arena;
    arena.alloc(112*MiB);
    auto put = [&](B p, size_t n) {
        Byte *d = arena.get<Byte>(n);
        CHECK(cudaMemcpy(d,p,n,cudaMemcpyHostToDevice));
        return d;
    };
    F dst = arena.get<float>(6144);
    for (int id : {0, 5555, 248077, 248319}) {
        auto token = put(w.embed->host+size_t(id)*embedBytes,embedBytes);
        auto ple = put(w.table->host+size_t(id)*1536,1536);
        auto head = put(w.a.tensors.at("output.weight").host+size_t(id)*2176,2176);
        checkEmbeddings<<<8,256>>>(token,ple,head,dst);
        float ref[6144], got[6144];
        CHECK(cudaMemcpy(got,dst,sizeof(got),cudaMemcpyDeviceToHost));
        require(bool(golden.read(reinterpret_cast<char *>(ref),sizeof(ref))), "short golden data");
        for (int i=0; i<6144; ++i)
            require(ref[i]==got[i], "ggml value mismatch " + std::to_string(id) + "/" + std::to_string(i));
    }
#ifdef QRAFT_DYNAMIC5S
    for (int l : {0, 7}) {
        for (string role : {"gate", "up"}) {
            const auto &t=w.a.tensors.at("blk."+std::to_string(l)+".ffn_"+role+"_exps.weight");
            require(t.type==IQ4XS,"expected IQ4_XS");
            for (int row : {0, 5555, 65535, 131071}) {
                auto raw=put(t.host+size_t(row)*rawGateStride,rawGateStride);
                checkXS<<<8,256>>>(raw,dst);
                float ref[2048],got[2048];
                CHECK(cudaMemcpy(got,dst,sizeof(got),cudaMemcpyDeviceToHost));
                require(bool(golden.read(reinterpret_cast<char *>(ref),sizeof(ref))),"short IQ4_XS samples");
                for (int i=0; i<2048; ++i)
                    require(ref[i]==got[i],"IQ4_XS mismatch "+std::to_string(row)+"/"+std::to_string(i));
            }
        }
    }
    fprintf(stderr,"ggml IQ4_XS exact=32768\n");
#endif
    require(golden.peek()==EOF,"unexpected golden data");
    fprintf(stderr,"ggml values exact=24576\n");
    // Eleven rows per expert force a full tile and a three-row tail.
    constexpr int N=11, K=rawGateBytes;
    auto gg=arena.get<Groups>(1);
    auto panel=arena.get<float>(GateStageFloats);
    auto y=arena.get<float>((Groups::longRows+256)*512*4);
    auto direct=arena.get<float>(N*9216);
    vector<int> ids(N*8);
    vector<float> in(N*2048);
    for (int i=0; i<N*8; ++i) ids[i]=(i+i/8)%8;
    for (int i=0; i<N*2048; ++i) in[i]=float((i*139)%367-183)/113.f;
    auto slots=reinterpret_cast<int *>(put((B)ids.data(),ids.size()*4));
    auto x=reinterpret_cast<float *>(put((B)in.data(),in.size()*4));
    const string layer=rawGateType==IQ4XS ? "blk.0." : "blk.32.";
    auto g=put(w.a.tensors.at(layer+"ffn_gate_exps.weight").host,8*K);
    auto u=put(w.a.tensors.at(layer+"ffn_up_exps.weight").host,8*K);
    require(u==g+8*K,"plane stride");
    auto zeros=arena.get<Byte>(2*MiB);
    CHECK(cudaMemset(zeros,0,2*MiB));
    CHECK(cudaMemset(gg,0,sizeof(Groups)));
    distribute<<<1,256>>>(gg,slots,N*8);
    scheduleTails<<<1,256>>>(gg);
    stageGateWindow(nullptr,gg,x,panel,false);
    rawSixWindow(nullptr,gg,g,u,x,panel,y);
    Bank bank{nullptr,g,K,K,8};
    rawSixVerify<<<dim3(128,9*N),128>>>(bank,zeros,zeros,x,direct,slots);
#ifdef QRAFT_DYNAMIC5S
    auto gate=arena.get<float>(N*4096);
    auto up=arena.get<float>(N*4096);
    stageGateRows<true,true>(nullptr,gg,x,panel);
    iqXsPanel(nullptr,gg,g,panel,gate);
    iqXsPanel(nullptr,gg,u,panel,up);
    swiglu<<<16*N,256>>>(gate,up);
    vector<float> separate(N*4096);
    CHECK(cudaMemcpy(separate.data(),gate,separate.size()*4,cudaMemcpyDeviceToHost));
#endif
    auto groups=std::make_unique<Groups>();
    CHECK(cudaMemcpy(groups.get(),gg,sizeof(Groups),cudaMemcpyDeviceToHost));
    vector<float> a(N*9216),b((Groups::longRows+256)*512*4);
    CHECK(cudaMemcpy(a.data(),direct,a.size()*4,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(b.data(),y,b.size()*4,cudaMemcpyDeviceToHost));
    int count=0;
    for (bool tail : {false,true})
        for (int j=0; j<(tail?groups->shortCount:groups->used); ++j) {
            auto tile=groups->list[tail?Groups::last-j:j];
            for (int i=0; i<tile.size; ++i) {
                int slot=groups->rows[tile.expert][tile.offset+i];
                int base=(tail?Groups::longRows+j:2*j)+i/4;
                for (int c=0; c<512; ++c) {
                    float v=a[(slot/8)*9216+(slot%8)*512+c];
                    float p=b[(base*512+c)*4+i%4];
                    require(std::isfinite(p) && v==p,"grouped gate mismatch at " + std::to_string(count));
#ifdef QRAFT_DYNAMIC5S
                    require(v==separate[slot*512+c],"IQ4_XS separate panel mismatch");
#endif
                    count++;
                }
            }
        }
    require(count==N*8*512,"lost routes");
    fprintf(stderr,"gate full and tail exact=%d\n",count);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
