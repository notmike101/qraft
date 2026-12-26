// Real GGUF weights and draws from measured prompt routing frequencies.
// This harness compares matrix products only. It does not generate tokens.
#include "../src/engine.cuh"
#include "../src/host_pack.h"
#include <random>
#ifdef AFFINE_GATE
#include "affine_arms.cuh"
constexpr int variants = 17;
constexpr int seeds[] = {22,107,62,83};
#else
constexpr int variants = 6;
constexpr int seeds[] = {22,107};
#endif
#ifdef ROUTED_TILES
#include <cuda_profiler_api.h>
static int sample;
#endif

template<int T,int N> void measure(Weights &model,int layer,const string &role,const int *counts) {
    constexpr int M=N==512 ? 2048 : 512;
    constexpr int stride=N/256*(T==Q4K ? 144 : T==Q5K ? 176 : 210);
    auto t=model.a.tensors.at("blk."+std::to_string(layer)+".ffn_"+role+"_exps.weight");
    require(t.type==T && t.rows==M && t.cols==N && t.bytes==size_t(stride)*M*256,"tensor shape");
    Arena mem;
    mem.alloc(512*MiB);
    auto raw=mem.get<Byte>(t.bytes),packed=mem.get<Byte>(t.bytes);
    auto groups=mem.get<Groups>(1);
    auto x=mem.get<float>(256*4096),y=mem.get<float>(256*8*M);
    CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
    vector<Byte> host(t.bytes);
    if constexpr (T==Q6K) packHostSix(host.data(),t.host,t.bytes/6720);
    else packHostBlocks<T==Q5K>(host.data(),t.host,t.bytes/(T==Q5K ? 176 : 144));
    CHECK(cudaMemcpy(packed,host.data(),t.bytes,cudaMemcpyHostToDevice));

    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int seed : seeds) for(int b : {240,256}) {
#ifdef ROUTED_TILES
        if (sample && (b!=256 || seed!=22)) continue;
#endif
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
        auto run=[&](int arm, bool wideOnly=false) {
#ifdef ROUTED_TILES
            static_assert(N==2048 && (T==Q4K || T==Q5K));
            if (arm < 0) {
                launchSplit<T,true>(nullptr,groups,raw,x,y,N,M,stride,false,b);
                return;
            }
#ifdef AFFINE_GATE
            (void)wideOnly;
            compareAffine<T>(groups,packed,x,y,b,arm);
#else
            constexpr int format = T==Q4K ? 1 : 2;
            // Include the short kernel for exact comparisons and CUDA event timing.
            // Nsight Compute inspects only the long kernel that changes.
            switch (arm) {
            case 0:
                matrixExpert<T,4,true,8,true,1,false,false,format,2048,2>
                    <<<dim3(32,b+96),128>>>(groups,packed,x,y,N,M,stride,false);
                break;
#define TILE(I,R,L,D) case I: routedTile<T,R,L,D><<<dim3(M/(4*R),b+96),128>>>(groups,packed,x,y); break
                TILE(1,4,3,false);
                TILE(2,4,4,false);
                TILE(3,4,4,true);
                TILE(4,8,2,false);
                TILE(5,8,2,true);
#undef TILE
            }
            if (!wideOnly)
                matrixExpert<T,8,true,4,true,1,true,false,format,2048,2>
                    <<<dim3(16,256),128>>>(groups,packed,x,y,N,M,stride,false);
#endif
#else
            (void)wideOnly;
            switch(arm) {
#define TRY(A,S,D) case A: launchSplit<T,true,(T==Q4K ? 1 : T==Q5K ? 2 : 3),S,D>(nullptr,groups,packed,x,y,N,M,stride,N==512,b); break
                TRY(0,0,0);
                TRY(1,N,0);
                TRY(2,0,1);
                TRY(3,N,1);
                TRY(4,0,2);
                TRY(5,N,2);
#undef TRY
                default: launchSplit<T,true>(nullptr,groups,raw,x,y,N,M,stride,N==512,b);
            }
#endif
        };
        for(int a=-1;a<variants;a++) {
            CHECK(cudaMemset(y,a<0 ? 254 : 255,out.size()*4));
            run(a);
            CHECK(cudaMemcpy(a<0 ? ref.data() : out.data(),y,out.size()*4,cudaMemcpyDeviceToHost));
#ifdef AFFINE_GATE
            if (a<0)
                for (float value : ref)
                    require(std::isfinite(value),"unwritten or nonfinite raw reference");
#endif
            if(a>=0) require(!memcmp(ref.data(),out.data(),out.size()*4),"prompt expert mismatch");
        }
        printf("exact layer=%d role=%s seed=%d batch=%d count=%zu\n",layer,role.c_str(),seed,b,ref.size());
#ifdef ROUTED_TILES
        if (sample) {
            CHECK(cudaProfilerStart());
            run(0,true);
            run(sample,true);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
            break;
        }
#endif
        for(int pass=-1;pass<8;pass++) for(int j=0;j<variants;j++) {
            int a=pass%2 ? variants-1-j : j;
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

#ifdef ROUTED_TILES
int main(int argc, char **argv) try {
    require(argc==1 || argc==3,"usage: test [4|5 arm]");
    int bits = argc==3 ? std::stoi(argv[1]) : 0;
    sample = argc==3 ? std::stoi(argv[2]) : 0;
    require(argc==1 || ((bits==4 || bits==5) && sample>=1 && sample<variants),"invalid tile probe");
#else
int main() try {
#endif
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
#ifdef AFFINE_GATE
    require(free>=23000*MiB,"GPU busy");
#else
    require(free>20ull*1024*MiB,"GPU busy");
#endif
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
#ifdef ROUTED_TILES
    if (bits!=5) measure<Q4K,2048>(model,0,"gate",counts[0]);
    if (bits!=4) measure<Q5K,2048>(model,25,"up",counts[25]);
#else
    measure<Q4K,2048>(model,0,"gate",counts[0]);
    measure<Q5K,512>(model,0,"down",counts[0]);
    measure<Q5K,2048>(model,25,"up",counts[25]);
    measure<Q6K,512>(model,25,"down",counts[25]);
#endif
    return 0;
} catch(const std::exception &err) {
    fprintf(stderr,"%s\n",err.what());
    return 1;
}
