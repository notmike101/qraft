// Offline feasibility of grouping two adjacent chunks in one FFN. Compare
// equal work, including both schedules, routing lists and staged activations.
#include "../src/engine.cuh"
#include "../src/host_pack.h"
#include <cuda_profiler_api.h>
#include <random>
#ifdef JOINT_WINDOW
#include "joint_window.cuh"
constexpr int trials = joint_window::arms;
#elif defined(WARP_GATE)
#include "warp_gate.cuh"
constexpr int trials = warpArms;
#else
constexpr int trials = 2;
#endif

namespace {
constexpr int windowLength = 192574;
#ifdef FOUR_CHUNKS
using Window = FourGroups;
constexpr int positions = 1024, finalStart = 191232;
#else
using Window = Groups;
constexpr int positions = 512, finalStart = 191744;
#endif
constexpr int windowRows = Window::longRows;
constexpr int capacity = (windowRows+256)*2048*4, output = positions*8*512, guard = 32;

template<int T, class G>
void combined(G *g, B gate, B up, C x, F panel, F first, F second) {
    stageGateWindow(nullptr,g,x,panel,T==Q5K);
    projectGateRows<T>(nullptr,g,gate,x,panel,first,G::capacity);
    projectGateRows<T>(nullptr,g,up,x,panel,second,G::capacity);
}

template<int T>
void measure(Weights &model, int layer, const vector<Byte> &trace, int seed, bool capture, int captureArm) {
    constexpr int stride = T==Q4K ? 1152 : 1408;
    Arena a;
    a.alloc(900*MiB);
    B raw[2], packed[2];
    for (int i=0; i<2; ++i) {
        auto t = model.a.tensors.at("blk."+std::to_string(layer)+(i ? ".ffn_up_exps.weight" :
                                                                     ".ffn_gate_exps.weight"));
        require(t.type==T && t.cols==2048 && t.rows==512 && t.bytes==256*512*stride,"weight shape");
        auto src = a.get<Byte>(t.bytes), dst = a.get<Byte>(t.bytes);
        vector<Byte> host(t.bytes);
        packHostBlocks<T==Q5K>(host.data(),t.host,t.bytes/(T==Q4K ? 144 : 176));
        CHECK(cudaMemcpy(src,t.host,t.bytes,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dst,host.data(),t.bytes,cudaMemcpyHostToDevice));
        raw[i] = src;
        packed[i] = dst;
    }
    auto g = a.get<Window>(1);
#if defined(FOUR_CHUNKS) && !defined(JOINT_WINDOW)
    auto halfGroup = a.get<Groups>(1);
#endif
    auto ids = a.get<int>(positions*8);
    F x = a.get<float>(positions*2048), y = a.get<float>(2*(output+guard)), z = y+output+guard;
    F panel = a.get<float>(capacity+guard);
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int start : {0,68864,132352,176128,finalStart,-1,-2}) {
        if (capture && start!=132352)
            continue;
        vector<int> routes(positions*8);
        for (int i=0; i<positions; ++i) {
            bool used[256] = {};
            for (int j=0; j<8; ++j) {
                // Exercise the maximum visits to a single expert and a uniform assignment.
                int expert = start==-1 ? j : start==-2 ? (8*i+j)%256 : trace[8*(layer*windowLength+start+i)+j];
                require(!used[expert],"repeated route");
                used[expert] = true;
                routes[8*i+j] = expert;
            }
        }
        std::mt19937 rng(seed+start+layer);
        vector<float> input(positions*2048), out(2*(output+guard)), ref(out.size());
        for (auto &v : input)
            v = (int(rng()%20379)-10189)/3611.f;
        CHECK(cudaMemcpy(ids,routes.data(),routes.size()*4,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
        auto run = [&](int arm) {
            int b = trials==2 && arm==0 ? positions/2 : positions;
            for (int pos=0; pos<positions; pos+=b) {
#if defined(FOUR_CHUNKS) && !defined(JOINT_WINDOW)
                if (arm==0) {
                    CHECK(cudaMemsetAsync(halfGroup->count,0,sizeof(halfGroup->count)));
                    distribute<<<b/32,256>>>(halfGroup,ids+8*pos,b*8);
                    scheduleTails<<<1,256>>>(halfGroup);
                    combined<T>(halfGroup,packed[0],packed[1],x+pos*2048,panel,y+pos*4096,z+pos*4096);
                    continue;
                }
#endif
                CHECK(cudaMemsetAsync(g->count,0,sizeof(g->count)));
                distribute<<<b/32,256>>>(g,ids+8*pos,b*8);
                scheduleTails<<<1,256>>>(g);
                if (arm<0) {
                    launchSplit<T,true>(nullptr,g,raw[0],x,y,2048,512,stride,false,b);
                    launchSplit<T,true>(nullptr,g,raw[1],x,z,2048,512,stride,false,b);
                }
#ifdef JOINT_WINDOW
                else if (!arm)
                    combined<T>(g,packed[0],packed[1],x,panel,y,z);
                else
                    joint_window::run<T>(arm,g,packed[0],packed[1],x,panel,y,z);
#elif defined(WARP_GATE)
                else
                    compareWarp<T>(arm,g,packed[0],packed[1],x,panel,y,z);
#else
                else if (positions==512 && arm==0) {
                    stageGateRows<true,T==Q5K>(nullptr,g,x+pos*2048,panel);
                    projectGateRows<T>(nullptr,g,packed[0],x+pos*2048,panel,y+pos*4096,b);
                    projectGateRows<T>(nullptr,g,packed[1],x+pos*2048,panel,z+pos*4096,b);
                } else {
                    combined<T>(g,packed[0],packed[1],x,panel,y,z);
                }
#endif
            }
        };
        for (int arm=-1; arm<trials; ++arm) {
            CHECK(cudaMemset(panel,255,(capacity+guard)*4));
            CHECK(cudaMemset(y,255,out.size()*4));
            run(arm);
            CHECK(cudaMemcpy(out.data(),y,out.size()*4,cudaMemcpyDeviceToHost));
            unsigned fences[guard];
            CHECK(cudaMemcpy(fences,panel+capacity,sizeof(fences),cudaMemcpyDeviceToHost));
            for (auto n : fences)
                require(n==~0u,"window staging overrun");
            if (arm<0) {
                ref = out;
                for (int off : {0,output+guard}) {
                    for (int j=0;j<output;++j)
                        require(std::isfinite(ref[off+j]),"invalid raw output");
                    for (int j=0;j<guard;++j)
                        require(std::isnan(ref[off+output+j]),"raw output overrun");
                }
            } else
                require(!memcmp(out.data(),ref.data(),out.size()*4),"paired window mismatch");
        }
        if (capture) {
            CHECK(cudaProfilerStart());
            run(0);
            run(captureArm);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
            break;
        }
        if (start<0)
            continue;
        for (int pass=-1;pass<12;++pass) {
            for (int i=0;i<trials;++i) {
                int arm = (pass+seed)%2 ? trials-1-i : i;
                if constexpr (trials>2)
                    arm = (arm+(pass+1)/2+seed)%trials;
                CHECK(cudaEventRecord(begin));
                for (int k=0;k<6;++k)
                    run(arm);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,begin,end));
                if (pass>=0)
                    printf("%d,%d,%d,%d,%d,%d,%d,%.6f\n",seed,layer,T==Q4K?4:5,start,pass,arm,
                           output*2,ms*1000/6);
            }
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc,char **argv) try {
    require(argc==2 || argc==3 || argc==4,"usage: trial seed [4|5 [arm]]");
    int seed=std::stoi(argv[1]), bits=argc>=3?std::stoi(argv[2]):0;
    require(argc==2 || bits==4 || bits==5,"invalid capture");
    const int arm=argc==4?std::stoi(argv[3]):1;
    require(arm>0 && arm<trials,"invalid arm");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    vector<Byte> trace(windowLength*40*8);
    std::ifstream f("results/v64-route.bin",std::ios::binary);
    f.read(reinterpret_cast<char *>(trace.data()),trace.size());
    require(f.good() && f.peek()==EOF,"invalid route file");
    puts("seed,layer,bits,start,pass,arm,exact,us");
    for (int layer : {0,7,16,23,24,25,32,39}) {
        if (bits && layer!=(bits==4?0:25))
            continue;
        if (layer<24)
            measure<Q4K>(model,layer,trace,seed,bits!=0,arm);
        else
            measure<Q5K>(model,layer,trace,seed,bits!=0,arm);
    }
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
