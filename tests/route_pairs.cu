// Replay only the routing in an isolated test. The engine never consumes this file.
#include "../src/engine.cuh"
#include "../src/host_pack.h"
#ifdef ROUTE_DOWN
#include "down_arms.cuh"
#else
#include "route_arms.cuh"
#endif
#include <cuda_profiler_api.h>
#include <random>

constexpr int promptTokens = 192574;
#ifdef ROUTE_DOWN
constexpr int maximumRows = 256 * 8 * 2048;
#else
constexpr int maximumRows = 256 * 8 * 512;
#endif
constexpr int guards = 32;

template<int T>
void measure(Weights &model, int layer, const vector<Byte> &trace, int seed, int sample) {
#ifdef ROUTE_DOWN
    constexpr int stride = T == Q5K ? 352 : 420, bits = T == Q5K ? 5 : 6;
#else
    constexpr int stride = T == Q4K ? 1152 : 1408, bits = T == Q4K ? 4 : 5;
#endif
    Arena arena;
    arena.alloc(900 * MiB);
#ifdef ROUTE_DOWN
    auto t = model.a.tensors.at("blk." + std::to_string(layer) + ".ffn_down_exps.weight");
    require(t.type==T && t.cols==512 && t.rows==2048 && t.bytes==256*2048*stride,"down shape");
    auto raw = arena.get<Byte>(t.bytes), packed = arena.get<Byte>(t.bytes);
    auto gate = arena.get<float>(256*4096), up = arena.get<float>(256*4096);
    auto copy = arena.get<float>(256*4096);
    CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
    vector<Byte> host(t.bytes);
    if constexpr (T==Q6K)
        packSignedSix(host.data(),t.host,t.bytes/6720);
    else
        packHostBlocks<true>(host.data(),t.host,t.bytes/176);
    CHECK(cudaMemcpy(packed,host.data(),t.bytes,cudaMemcpyHostToDevice));
#else
    B packed[2], raw[2];
    for (int i = 0; i < 2; ++i) {
        auto t = model.a.tensors.at("blk." + std::to_string(layer) + (i ? ".ffn_up_exps.weight" :
                                                                     ".ffn_gate_exps.weight"));
        require(t.type == T && t.cols == 2048 && t.rows == 512 && t.bytes == 256 * 512 * stride,
                "unexpected expert tensor");
        auto a = arena.get<Byte>(t.bytes);
        auto b = arena.get<Byte>(t.bytes);
        vector<Byte> host(t.bytes);
        packHostBlocks<T==Q5K>(host.data(),t.host,t.bytes/(T==Q4K ? 144 : 176));
        CHECK(cudaMemcpy(a,t.host,t.bytes,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(b,host.data(),t.bytes,cudaMemcpyHostToDevice));
        raw[i] = a;
        packed[i] = b;
    }
#endif
    auto groups = arena.get<Groups>(1);
#ifdef ROUTE_DOWN
    F y = arena.get<float>(maximumRows+guards);
    constexpr int tempFloats = 240*12288;
#else
    F x = arena.get<float>(256*2048), y = arena.get<float>(2*(maximumRows+guards));
    constexpr int tempFloats = GateStageFloats;
#endif
    F temp = arena.get<float>(tempFloats+guards);
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    // Last case routes all positions to eight experts. It has no short tiles.
    for (int start : {0,68864,132352,176128,192000,149760,-1}) {
        if (sample && start != 132352)
            continue;
        int b = start==149760 ? 240 : 256, size = b*(maximumRows/256);
        auto h = std::make_unique<Groups>();
        for (int i = 0; i < b; ++i) {
            bool used[256] = {};
            for (int j = 0; j < 8; ++j) {
                int id = start < 0 ? j : trace[8*(layer*promptTokens+start+i)+j];
                require(!used[id],"invalid trace");
                used[id] = true;
                h->rows[id][h->count[id]++] = 8*i+j;
            }
        }
        int pairs = 0;
        for (int n : h->count)
            pairs += (n+3)/16;
        CHECK(cudaMemcpy(groups,h.get(),sizeof(Groups),cudaMemcpyHostToDevice));
        scheduleTails<<<1,256>>>(groups);
        CHECK(cudaMemcpy(h.get(),groups,sizeof(Groups),cudaMemcpyDeviceToHost));
        require(h->used<=b+96 && h->shortCount<=256, "bad schedule");
        std::mt19937 rng(seed+layer+start);
#ifdef ROUTE_DOWN
        vector<float> input(b*4096), out(size+guards), ref(out.size());
        for (auto dst : {gate,up}) {
            for (auto &v : input)
                v = (int(rng()%20379)-10189)/3611.f;
            CHECK(cudaMemcpy(dst,input.data(),input.size()*4,cudaMemcpyHostToDevice));
        }
        auto run = [&](int arm) {
            if (arm < 0) {
                CHECK(cudaMemcpyAsync(copy,gate,b*4096*4,cudaMemcpyDeviceToDevice));
                swiglu<<<16*b,256>>>(copy,up);
                launchSplit<T,true>(nullptr,groups,raw,copy,y,512,2048,stride,true,b);
            } else {
                downTrial<T>(arm,groups,packed,gate,up,temp,y,b);
            }
        };
        constexpr int products = 1;
#else
        constexpr int products = 2;
        vector<float> input(b*2048), out(2*(size+guards)), ref(out.size());
        for (auto &v: input)
            v = (int(rng()%20379)-10189)/3611.f;
        CHECK(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
        auto run = [&](int arm) {
            if (arm < 0) {
                for (int i = 0; i < 2; ++i)
                    launchSplit<T,true>(nullptr,groups,raw[i],x,y+i*(size+guards),2048,512,stride,false,b);
            } else {
                pairTrial<T>(arm,groups,packed[0],packed[1],x,temp,y,y+size+guards,b);
            }
        };
#endif
        for (int a = -1; a < PairArms; ++a) {
            if (sample && a>0 && a!=sample)
                continue;
            CHECK(cudaMemset(y,255,out.size()*4));
            CHECK(cudaMemset(temp,255,(tempFloats+guards)*4));
            run(a);
            CHECK(cudaMemcpy(out.data(),y,out.size()*4,cudaMemcpyDeviceToHost));
            unsigned guard[guards];
            CHECK(cudaMemcpy(guard,temp+tempFloats,sizeof(guard),cudaMemcpyDeviceToHost));
            for (auto v : guard)
                require(v==~0u,"gate staging overrun");
            if (a<0) {
                ref = out;
                for (int offset=0; offset<products*(size+guards); offset+=size+guards) {
                    for (int j=0; j<size; ++j)
                        require(std::isfinite(ref[offset+j]),"invalid reference");
                    for (int j=0; j<guards; ++j)
                        require(std::isnan(ref[offset+size+j]),"reference overrun");
                }
            } else
                require(!memcmp(out.data(),ref.data(),ref.size()*4),"route pair mismatch");
        }
        if (sample) {
            CHECK(cudaProfilerStart());
            run(0);
            run(sample);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
            break;
        }
        if (start<0)
            continue;
        for (int pass=-1;pass<8;++pass) {
            for (int j=0;j<PairArms;++j) {
                int arm = (pass+seed)%2 ? PairArms-1-j : j;
                CHECK(cudaEventRecord(begin));
                for (int k=0;k<4;++k)
                    run(arm);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,begin,end));
                if (pass>=0)
                    printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f\n",seed,layer,bits,start,b,
                           h->used,h->shortCount,pairs,pass,arm,products*size,ms*250);
            }
        }
        fflush(stdout);
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}

int main(int argc, char **argv) try {
    require(argc==2 || argc==4, "usage: executable seed [bits arm]");
    int seed=std::stoi(argv[1]), bits=argc==4?std::stoi(argv[2]):0, sample=argc==4?std::stoi(argv[3]):0;
#ifdef ROUTE_DOWN
    constexpr int first = 5;
#else
    constexpr int first = 4;
#endif
    require(argc==2 || ((bits==first || bits==first+1) && sample>0 && sample<PairArms),"invalid probe");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    vector<Byte> trace(promptTokens*40*8);
    std::ifstream f("results/v64-route.bin",std::ios::binary);
    f.read(reinterpret_cast<char *>(trace.data()),trace.size());
    require(f.good() && f.peek()==EOF, "incomplete prompt route trace");
    puts("seed,layer,bits,start,batch,regular,tails,pairs,pass,arm,exact,us");
#ifdef ROUTE_DOWN
    if (bits!=6)
        measure<Q5K>(model,0,trace,seed,sample);
    if (bits!=5)
        measure<Q6K>(model,25,trace,seed,sample);
#else
    if (bits!=5)
        measure<Q4K>(model,0,trace,seed,sample);
    if (bits!=4)
        measure<Q5K>(model,25,trace,seed,sample);
#endif
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
