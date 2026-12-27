// Four-chunk factorial comparison. Hold routing constant and include
// staging, compacting, projecting and activating in each timed variant.
#include "../src/engine.cuh"
#include "../src/host_pack.h"
#include <cuda_profiler_api.h>
#include <random>

namespace {
using namespace fusion_window;
constexpr int arms = 4;
constexpr int length = 192574, batch = G::capacity, slots = batch*8;
constexpr int guard = 32, output = slots*2048, plane = slots*512;
constexpr int panelSize = (G::longRows+256)*2048*4, activation = panelSize/4;

void checkFence(C p) {
    unsigned fence[guard];
    CHECK(cudaMemcpy(fence,p,sizeof(fence),cudaMemcpyDeviceToHost));
    for (auto v : fence) require(v==~0u,"projection overrun");
}

void checkIndex(const G &g, const Index *device, int start) {
    Index idx;
    CHECK(cudaMemcpy(&idx,device,sizeof(idx),cudaMemcpyDeviceToHost));
    require(idx.pairs>=0 && idx.pairs<=Index::maxPair &&
            idx.singles>=0 && idx.singles<=Index::maxSingle,"compact overflow");
    int p = 0, s = 0;
    for (int i=0;i<g.used;++i) {
        Tile t = g.list[i];
        if (t.offset%16) continue;
        if (g.count[t.expert]-t.offset>=13) {
            require(p<idx.pairs && idx.pair[p++]==i && i+1<g.used &&
                    g.list[i+1].expert==t.expert && g.list[i+1].offset==t.offset+8,"pair mismatch");
        } else
            require(s<idx.singles && idx.single[s++]==i,"single mismatch");
    }
    require(s==idx.singles && p==idx.pairs && 2*p+s==g.used,"compact mismatch");
    if (start==-3) require(g.shortCount==256,"tail limit");
    if (start==-4) require(s==Index::maxSingle,"single limit");
    if (start==-5) require(p==Index::maxPair,"pair limit");
}

// Compare all occupied activation components. Check padding is initialized
// before comparing all published down outputs (including rank order).
void checkActivation(const G &g, C data, vector<float> &ref, bool raw) {
    vector<float> host(activation);
    CHECK(cudaMemcpy(host.data(),data,activation*4,cudaMemcpyDeviceToHost));
    int live = 0;
    for (int group=0;group<G::longRows+256;++group) {
        bool tail = group>=G::longRows;
        int i = tail ? group-G::longRows : group/2;
        bool used = i<(tail ? g.shortCount : g.used);
        int n = used ? g.list[tail ? G::last-i : i].size-(tail ? 0 : 4*(group%2)) : 0;
        for (int j=0;j<2048;++j) {
            int k = group*2048+j;
            if (!(used ? std::isfinite(host[k]) : std::isnan(host[k])))
                throw std::runtime_error("unwritten or stray panel");
            if (j%4<n) {
                ++live;
                if (!raw && memcmp(&ref[k],&host[k],4)) throw std::runtime_error("activation mismatch");
            }
        }
    }
    require(live==plane,"missing routes");
    if (raw) ref = std::move(host);
    checkFence(data+activation);
}

template<int T>
void measure(Weights &model, int layer, const vector<Byte> &trace, int seed, bool capture, int choice) {
    const string key = "blk."+std::to_string(layer)+".ffn_";
    Arena arena;
    arena.alloc(1600*MiB);
    B raw[3], packed[3];
    auto down = model.a.tensors.at(key+"down_exps.weight").type;
    require(down==Q5K || down==Q6K,"down format");
    int bytes = down==Q5K ? 352 : 420;
    constexpr int stride = T==Q4K ? 1152 : 1408;
    for (int i=0;i<3;++i) {
        auto t = model.a.tensors.at(key+(i==0?"gate":i==1?"up":"down")+"_exps.weight");
        require(t.type==(i<2?T:down) && t.cols==(i<2?2048:512) && t.rows==(i<2?512:2048) &&
                t.bytes==256*t.rows*(i<2?stride:bytes),"tensor shape");
        auto src = arena.get<Byte>(t.bytes), dst = arena.get<Byte>(t.bytes);
        vector<Byte> host(t.bytes);
        if (t.type==Q6K) packSignedSix(host.data(),t.host,t.bytes/6720);
        else if (t.type==Q5K) packHostBlocks<true>(host.data(),t.host,t.bytes/176);
        else packHostBlocks<false>(host.data(),t.host,t.bytes/144);
        CHECK(cudaMemcpy(src,t.host,t.bytes,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dst,host.data(),t.bytes,cudaMemcpyHostToDevice));
        raw[i] = src;
        packed[i] = dst;
    }
    auto g = arena.get<G>(1);
    auto idx = arena.get<Index>(1);
    auto ids = arena.get<int>(slots);
    F x = arena.get<float>(batch*2048), y = arena.get<float>(plane+guard), z = arena.get<float>(plane+guard);
    F panel = arena.get<float>(panelSize+guard), act = arena.get<float>(activation+guard);
    F out = arena.get<float>(output+guard);
    vector<float> reference(output+guard), result(output+guard), refPanel, input(batch*2048);
    vector<int> routes(slots);
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int start : {0,68864,132352,176128,191232,-1,-2,-3,-4,-5}) {
        if (capture && start!=132352) continue;
        for (int i=0;i<batch;++i) {
            bool used[256] = {};
            for (int j=0;j<8;++j) {
                int k = i*8+j;
                // Distribute 1, 5 or 13 visits to all 256 experts first.
                // Add waves of 16 to saturate each independent bound.
                int n = start==-3 ? 1 : start==-4 ? 5 : 13;
                int e = start>=0 ? trace[8*(layer*length+start)+k] : start==-1 ? j :
                        start==-2 || k<256*n ? k%256 : ((i/16)*8+j)%256;
                require(!used[e],"route collision");
                used[e] = true;
                routes[k] = e;
            }
        }
        std::mt19937 rng(seed+layer+start);
        for (auto &v : input) v = (int(rng()%20379)-10189)/3611.f;
        CHECK(cudaMemcpy(ids,routes.data(),slots*4,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
        CHECK(cudaMemset(g->count,0,sizeof(g->count)));
        distribute<<<slots/256,256>>>(g,ids,slots);
        scheduleTails<<<1,256>>>(g);
        auto list = std::make_unique<G>();
        CHECK(cudaMemcpy(list.get(),g,sizeof(G),cudaMemcpyDeviceToHost));
        require(list->used<=G::longRows/2 && list->shortCount<=256 &&
                list->used+list->shortCount<=G::last+1,"schedule overflow");
        auto run = [&](int arm) {
            if (arm<0) {
                launchSplit<T,true>(nullptr,g,raw[0],x,y,2048,512,stride,false,batch);
                launchSplit<T,true>(nullptr,g,raw[1],x,z,2048,512,stride,false,batch);
            } else {
                if (arm&1) compact<<<1,32>>>(g,idx);
                stageGateWindow(nullptr,g,x,panel,T==Q5K || arm>=2);
                if (arm==0) {
                    projectGateRows<T>(nullptr,g,packed[0],x,panel,y,batch);
                    projectGateRows<T>(nullptr,g,packed[1],x,panel,z,batch);
                } else if (arm==1) {
                    project<T,false,true>(nullptr,g,idx,packed[0],nullptr,x,panel,y);
                    project<T,false,true>(nullptr,g,idx,packed[1],nullptr,x,panel,z);
                } else if (arm==2)
                    return project<T,true,false>(nullptr,g,idx,packed[0],packed[1],x,panel,act);
                else
                    return project<T,true,true>(nullptr,g,idx,packed[0],packed[1],x,panel,act);
            }
            activateDown<true,G::longRows><<<dim3(2,G::longRows+256),256>>>(
                g,y,z,reinterpret_cast<float4 *>(act));
        };
        for (int arm=-1;arm<arms;++arm) {
            for (auto p : {y,z}) CHECK(cudaMemset(p,255,(plane+guard)*4));
            CHECK(cudaMemset(panel,255,(panelSize+guard)*4));
            CHECK(cudaMemset(act,255,(activation+guard)*4));
            CHECK(cudaMemset(out,255,(output+guard)*4));
            run(arm);
            if (arm>=0 && (arm&1)) checkIndex(*list,idx,start);
            checkActivation(*list,act,refPanel,arm<0);
            checkFence(panel+panelSize);
            checkFence(y+plane);
            checkFence(z+plane);
            if (arm<0) {
                swiglu<<<16*batch,256>>>(y,z);
                if (down==Q5K) launchSplit<Q5K,true>(nullptr,g,raw[2],y,out,512,2048,bytes,true,batch);
                else launchSplit<Q6K,true>(nullptr,g,raw[2],y,out,512,2048,bytes,true,batch);
                CHECK(cudaMemcpy(reference.data(),out,reference.size()*4,cudaMemcpyDeviceToHost));
                for (int i=0;i<output;++i)
                    if (!std::isfinite(reference[i])) throw std::runtime_error("missing raw output");
                checkFence(out+output);
            } else {
                if (down==Q5K) launchActivatedDown<Q5K>(nullptr,g,packed[2],act,out,batch);
                else launchActivatedDown<Q6K>(nullptr,g,packed[2],act,out,batch);
                CHECK(cudaMemcpy(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost));
                require(!memcmp(reference.data(),result.data(),result.size()*4),"down mismatch");
            }
        }
        auto report = [&](int pass, int arm, float us) {
            printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f\n",seed,layer,T==Q4K?4:5,
                   down==Q5K?5:6,start,list->used,list->shortCount,pass,arm,plane,output,us);
        };
        if (capture) {
            CHECK(cudaProfilerStart());
            run(0);
            run(choice);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
            report(-1,choice,0);
            break;
        }
        if (start<0) {
            for (int arm=0;arm<arms;++arm) report(-1,arm,0);
            continue;
        }
        for (int pass=-1;pass<12;++pass) {
            for (int i=0;i<arms;++i) {
                int arm = (pass+seed)%2 ? arms-1-i : i;
                arm = (arm+(pass+1)/2+seed)%arms;
                CHECK(cudaEventRecord(begin));
                for (int k=0;k<6;++k) run(arm);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,begin,end));
                if (pass>=0) report(pass,arm,ms*1000/6);
            }
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc,char **argv) try {
    require(argc==2 || argc==4,"usage: fusion_window seed [4|5 arm]");
    int seed=std::stoi(argv[1]), bits=argc==4?std::stoi(argv[2]):0;
    int arm=argc==4?std::stoi(argv[3]):1;
    require((argc==2 || bits==4 || bits==5) && arm>0 && arm<arms,"invalid capture");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    vector<Byte> trace(length*40*8);
    std::ifstream f("results/v64-route.bin",std::ios::binary);
    f.read(reinterpret_cast<char *>(trace.data()),trace.size());
    require(f.good() && f.peek()==EOF,"invalid route file");
    puts("seed,layer,bits,down,start,regular,tails,pass,arm,activation,output,us");
    for (int layer : {0,7,16,23,24,25,32,39}) {
        if (bits && layer!=(bits==4?0:25)) continue;
        if (layer<24) measure<Q4K>(model,layer,trace,seed,bits!=0,arm);
        else measure<Q5K>(model,layer,trace,seed,bits!=0,arm);
    }
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
