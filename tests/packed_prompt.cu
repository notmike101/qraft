// Real GGUF weights and draws from measured prompt routing frequencies.
// This harness compares matrix products only. It does not generate tokens.
#include "../src/engine.cuh"
#include "../src/host_pack.h"
#include <random>

template<int T,int N> void measure(Weights &model,int layer,const string &role,const int *counts) {
    constexpr int M=N==512 ? 2048 : 512;
    constexpr int stride=N/256*(T==Q4K ? 144 : T==Q5K ? 176 : 210);
    auto t=model.a.tensors.at("blk."+std::to_string(layer)+".ffn_"+role+"_exps.weight");
    require(t.type==T && t.rows==M && t.cols==N && t.bytes==size_t(stride)*M*256,"tensor shape");
    Arena mem;
    mem.alloc(800*MiB);
    auto raw=mem.get<Byte>(t.bytes),packed=mem.get<Byte>(t.bytes);
    auto signedData=mem.get<Byte>(t.bytes);
    auto groups=mem.get<Groups>(1);
    auto x=mem.get<float>(256*4096),y=mem.get<float>(256*8*M);
    CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
    vector<Byte> host(t.bytes);
    if constexpr (T==Q6K) packHostSix(host.data(),t.host,t.bytes/6720);
    else packHostBlocks<T==Q5K>(host.data(),t.host,t.bytes/(T==Q5K ? 176 : 144));
    CHECK(cudaMemcpy(packed,host.data(),t.bytes,cudaMemcpyHostToDevice));

    packSignedSix(host.data(),t.host,t.bytes/6720);
    CHECK(cudaMemcpy(signedData,host.data(),t.bytes,cudaMemcpyHostToDevice));
    recodeSix<32><<<256*512,256>>>(packed);
    vector<Byte> compare(t.bytes);
    CHECK(cudaMemcpy(compare.data(),packed,t.bytes,cudaMemcpyDeviceToHost));
    require(compare==host,"host packing disagrees with device");
    packHostSix(host.data(),t.host,t.bytes/6720);
    CHECK(cudaMemcpy(packed,host.data(),t.bytes,cudaMemcpyHostToDevice));
    puts("verified CPU vs GPU 220200960 bytes");
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int seed : {22,107}) for(int b : {240,256}) {
        std::mt19937 rng(seed);
        std::discrete_distribution<int> pick(counts,counts+256);
        auto h=std::make_unique<Groups>();
        for(int i=0;i<b;i++) {
            bool used[256]={};
            for(int k=0;k<8;k++) {
                int e;
                do {e=pick(rng);} while(used[e]);
                used[e]=true;
                h->rows[e][h->count[e]++]=8*i+k;
            }
        }
        CHECK(cudaMemcpy(groups,h.get(),sizeof(Groups),cudaMemcpyHostToDevice));
        scheduleTails<<<1,256>>>(groups);
        vector<float> input(b*4096),out(b*8*M),ref(out.size());
        for(auto &v:input) v=(int(rng()%20379)-10189)/3611.f;
        CHECK(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
        auto run=[&](int arm) {
            switch(arm) {
#define TRY(A,S,D) case A: launchSplit<T,true,(T==Q4K ? 1 : T==Q5K ? 2 : 3),S,D>(nullptr,groups,(A==0?packed:signedData),x,y,N,M,stride,N==512,b); break
                TRY(0,0,0);
                TRY(1,N,3);
                TRY(2,N,4);
                TRY(3,N,5);
                TRY(4,N,6);
                TRY(5,0,5);
#undef TRY
                default: launchSplit<T,true>(nullptr,groups,raw,x,y,N,M,stride,N==512,b);
            }
        };
        for(int a=-1;a<6;a++) {
            CHECK(cudaMemset(y,a<0 ? 254 : 255,out.size()*4));
            run(a);
            CHECK(cudaMemcpy(a<0 ? ref.data() : out.data(),y,out.size()*4,cudaMemcpyDeviceToHost));
            if(a>=0) require(!memcmp(ref.data(),out.data(),out.size()*4),"prompt expert mismatch");
        }
        printf("exact layer=%d role=%s seed=%d batch=%d count=%zu\n",layer,role.c_str(),seed,b,ref.size());
        for(int pass=-1;pass<8;pass++) for(int j=0;j<6;j++) {
            int a=pass%2 ? 5-j : j;
            CHECK(cudaEventRecord(start));
            for(int rep=0;rep<12;rep++) run(a);
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,start,stop));
            if(pass>=0) printf("timing layer=%d role=%s seed=%d batch=%d pass=%d arm=%d us=%.4f\n",
                layer,role.c_str(),seed,b,pass,a,ms*1000/12);
        }
        fflush(stdout);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}

int main() try {
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>20ull*1024*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    int counts[40][256];
    std::ifstream f("results/prefix-150000.bin",std::ios::binary);
    f.seekg(-std::streamoff(sizeof(counts)+8),std::ios::end);
    f.read((char*)counts,sizeof(counts));
    require(f.good(),"route frequency file");
    for(auto &row:counts) {
        int sum=0,used=0;
        for(int n:row) {
            require(n>=0 && n<=150000,"invalid frequency");
            sum+=n;
            used+=n>0;
        }
        require(used>=8 && sum==1200000,"route sample");
    }
    measure<Q6K,512>(model,25,"down",counts[25]);
    return 0;
} catch(const std::exception &err) {
    fprintf(stderr,"%s\n",err.what());
    return 1;
}

