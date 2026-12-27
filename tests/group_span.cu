// Equal 3,072-position strips. All arms build lists, stage both tile types,
// compute activated gate/up and write every down result at its source rank.
#include "../src/engine.cuh"
#include <random>
#include <cuda_profiler_api.h>

namespace {
constexpr int positions = 3072, length = 192574;
constexpr int bank = 256*16*33*258*sizeof(float);
constexpr int rankSize = 8*2048;
constexpr int fence = 64;
struct Layer {
    B gate, up, down;
    C inputs;
    const int *ids;
    Byte *scratch;
};

void checkGuard(C ptr) {
    unsigned words[fence];
    CHECK(cudaMemcpy(words,ptr,sizeof(words),cudaMemcpyDeviceToHost));
    for (auto n : words) require(n==~0u,"loan fence");
}

template<int Batch, int T, int D>
void strip(const Layer &a, float *record = nullptr, int boundary = 0) {
    using List = RouteGroups<Batch>;
    using Schedule = fusion_window::PanelSchedule<List>;
    static_assert(Batch==1024 || Batch==1536);
    constexpr bool delayed = Batch==1536;
    constexpr int inputSize = delayed ? List::longRows*2048*4 : Batch*20480;
    constexpr int activation = (List::longRows+256)*512*4;
    static_assert(inputSize>=Batch*rankSize+fence);
    static_assert(inputSize>=(List::longRows+(delayed ? 0 : 256))*2048*4);
    static_assert(!delayed || (LongDownRows+256)*2048*4<=inputSize);
    Arena loan;
    loan.borrowed = true;
    loan.data = a.scratch;
    loan.size = bank;
    F base = loan.get<float>(inputSize), act = loan.get<float>(activation);
    auto list = loan.get<List>(1);
    auto index = loan.get<Schedule>(1);
    // Account for the engine's router output, coefficients, choices and
    // shared gate scalar. Timing uses frozen choices outside the loan.
    loan.get<float>(Batch*256);
    loan.get<float>(Batch*8);
    loan.get<int>(Batch*8);
    loan.get<float>(Batch);
    if constexpr (delayed)
        require(loan.size-loan.used==425472,"capacity mismatch");
    for (int p=0;p<positions;p+=Batch) {
        C input = a.inputs + p*2048;
        CHECK(cudaMemsetAsync(list->count,0,sizeof(list->count)));
        distribute<<<Batch*8/256,256>>>(list,a.ids+p*8,Batch*8);
        scheduleTails<<<1,256>>>(list);
        fusion_window::compact<<<1,32>>>(list,index);
        stageGateWindow(nullptr,list,input,base,!delayed);
        if constexpr (delayed) {
            fusion_window::regular<T,true,true>(nullptr,list,index,a.gate,a.up,base,act);
            // These 8 MiB now occupy a dead slice of the 102 MiB input.
            stageGateRows<false,true>(nullptr,list,input,base);
            fusion_window::panelProjection<T,8,4,4,false,1,true,false>
                <<<dim3(32,256),128>>>(list,index,a.gate,a.up,base,act);
        } else
            fusion_window::project<T,true,true>(nullptr,list,index,a.gate,a.up,input,base,act);
        if (record) {
            CHECK(cudaMemset(base,255,(Batch*rankSize+fence)*sizeof(float)));
            Schedule h;
            CHECK(cudaMemcpy(&h,index,sizeof(h),cudaMemcpyDeviceToHost));
            int tails;
            CHECK(cudaMemcpy(&tails,&list->shortCount,sizeof(int),cudaMemcpyDeviceToHost));
            require(h.pairs>=0 && h.pairs<=Schedule::maxPair &&
                        h.singles>=0 && h.singles<=Schedule::maxSingle && tails>=0 && tails<=256,
                    "schedule capacity");
            if (delayed && boundary==-3) require(tails==256,"expected maximal tail list");
            if (delayed && boundary==-4) require(h.singles==Schedule::maxSingle,"expected maximal singles");
            if (delayed && boundary==-5) require(h.pairs==Schedule::maxPair,"expected maximal pairs");
        }
        launchActivatedDown<D>(nullptr,list,a.down,act,base,Batch);
        if (record) {
            CHECK(cudaMemcpy(record+p*rankSize,base,Batch*rankSize*sizeof(float),cudaMemcpyDeviceToHost));
            checkGuard(base+Batch*rankSize);
            checkGuard(reinterpret_cast<C>(a.scratch+bank));
        }
    }
}

template<int T, int D>
void measure(Weights &model, const vector<Byte> &trace, int l, int seed, bool capture) {
    Arena arena;
    arena.alloc(1024*MiB);
    auto pack = [&](const string &kind, int type) {
        auto t = model.a.tensors.at("blk."+std::to_string(l)+".ffn_"+kind+"_exps.weight");
        const int bytes = type==Q4K ? 144 : type==Q5K ? 176 : 210;
        require(t.type==type && t.bytes==size_t(256)*2048*512/256*bytes &&
                    t.rows==(kind=="down" ? 2048 : 512) && t.cols==(kind=="down" ? 512 : 2048),
                "unexpected weights");
        auto device = arena.get<Byte>(t.bytes);
        vector<Byte> cpu(t.bytes);
        if (type==Q6K) packSignedSix(cpu.data(),t.host,t.bytes/6720);
        else if (type==Q5K) packHostBlocks<true>(cpu.data(),t.host,t.bytes/176);
        else packHostBlocks<false>(cpu.data(),t.host,t.bytes/144);
        CHECK(cudaMemcpy(device,cpu.data(),t.bytes,cudaMemcpyHostToDevice));
        return device;
    };
    auto ids = arena.get<int>(positions*8);
    auto x = arena.get<float>(positions*2048);
    Layer a{pack("gate",T),pack("up",T),pack("down",D),x,ids,arena.get<Byte>(bank+fence*4)};
    CHECK(cudaMemset(a.scratch+bank,255,fence*4));
    vector<float> ref(positions*rankSize), test(positions*rankSize), input(positions*2048);
    vector<int> routes(positions*8);
    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int start : {0,68864,130816,174336,189184,-1,-2,-3,-4,-5}) {
        if (capture && start!=130816) continue;
        std::mt19937 rng(seed+l+start);
        for (auto &v : input) v = (int(rng()%20379)-10189)/3611.f;
        for (int i=0;i<positions;++i) {
            bool used[256] = {};
            for (int j=0;j<8;++j) {
                int k = i*8+j, slot = k%(1536*8);
                int n = start==-3 ? 1 : start==-4 ? 5 : 13;
                int expert = start>=0 ? trace[(l*length+start)*8+k] : start==-1 ? j :
                    start==-2 || slot<256*n ? slot%256 : ((i/16)*8+j)%256;
                require(!used[expert],"duplicate route");
                used[expert] = true;
                routes[k] = expert;
            }
        }
        CHECK(cudaMemcpy(ids,routes.data(),routes.size()*sizeof(int),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(x,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
        strip<1024,T,D>(a,ref.data(),start);
        strip<1536,T,D>(a,test.data(),start);
        for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("missing rank");
        require(!memcmp(ref.data(),test.data(),ref.size()*4),"six-chunk result mismatch");
        auto run = [&](int parts) {
            if (parts==4) strip<1024,T,D>(a);
            else strip<1536,T,D>(a);
        };
        auto report = [&](int pass,int parts,int order,float ms) {
            printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f\n",seed,l,T==Q4K?4:5,D==Q5K?5:6,start,
                   int(ref.size()),pass,parts,order,ms);
        };
        if (capture) {
            CHECK(cudaProfilerStart());
            run(4);
            run(6);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
        }
        if (capture || start<0) {
            report(-1,4,0,0);
            report(-1,6,1,0);
            continue;
        }
        // Each observation covers a whole strip. Include clear, list
        // construction, down, tail staging and host launch overhead.
        for (int pass=-1;pass<10;pass++) {
            for (int j=0;j<2;j++) {
                int parts = (pass+seed+j)%2 ? 4 : 6;
                CHECK(cudaEventRecord(begin));
                for (int rep=0;rep<3;rep++) run(parts);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,begin,end));
                if (pass>=0) report(pass,parts,j,ms/3);
            }
        }
        checkGuard(reinterpret_cast<C>(a.scratch+bank));
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc, char **argv) try {
    require(argc==2 || argc==3,"usage: group_span seed [4|5]");
    int seed = std::stoi(argv[1]), bits = argc==3 ? std::stoi(argv[2]) : 0;
    require(seed>=5 && (!bits || bits==4 || bits==5),"arguments");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    vector<Byte> trace(length*40*8);
    std::ifstream f("results/v64-route.bin",std::ios::binary);
    f.read(reinterpret_cast<char *>(trace.data()),trace.size());
    require(f.good() && f.peek()==EOF,"invalid route file");
    puts("seed,layer,gate,down,start,exact,pass,parts,order,strip_ms");
    for (int l : {2,7,16,23,24,25,32,39}) {
        if (bits && l!=(bits==4?2:25)) continue;
        auto down = model.a.tensors.at("blk."+std::to_string(l)+".ffn_down_exps.weight").type;
        if (l<24 && down==Q5K) measure<Q4K,Q5K>(model,trace,l,seed,bits!=0);
        else if (l<24) measure<Q4K,Q6K>(model,trace,l,seed,bits!=0);
        else if (down==Q5K) measure<Q5K,Q5K>(model,trace,l,seed,bits!=0);
        else measure<Q5K,Q6K>(model,trace,l,seed,bits!=0);
    }
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
