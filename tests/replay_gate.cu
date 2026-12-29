// Same shape and ordering as gate_tiles, using a full review round per graph.
// Restore only the addressed planes, at their original physical slot indices.
#include "../src/engine.cuh"
#include "gate_sample.cuh"
#include <cuda_profiler_api.h>

namespace cg {
constexpr int policy = 1;
#include "gate_policy.cuh"
}
namespace cs {
constexpr int policy = 2;
#include "gate_policy.cuh"
}
namespace bypass {
constexpr int policy = 3;
#include "gate_policy.cuh"
}

namespace {
using namespace gate_sample;

struct Sample {
    Bank bank{};
    Row rows[2];
    Byte *g, *u;
    F x, y;
    int *ids, *peer;
    bool active[16]{};
    int positions;

    void load(Arena &a, std::ifstream &in, int width) {
        positions = width;
        auto read = [&](void *p, size_t n) {
            in.read(reinterpret_cast<char *>(p), n);
            require(in.good(), "truncated gate file");
        };
        read(&bank.gate, sizeof(int));
        read(&bank.slots, sizeof(int));
        require((bank.gate==589824 || bank.gate==720896) && bank.slots>0 && bank.slots<=256, "bank shape");
        read(rows, width*sizeof(Row));
        bank.base = a.get<Byte>(bank.offset(2, bank.slots));
        g = a.get<Byte>(sharedBytes);
        u = a.get<Byte>(sharedBytes);
        x = a.get<float>(2048*width);
        y = a.get<float>(9216*width);
        ids = a.get<int>(8*width);
        peer = a.get<int>(8*width);
        vector<Byte> tmp(sharedBytes);
        auto loadPlane = [&](Byte *dst, int n) {
            read(tmp.data(), n);
            CHECK(cudaMemcpy(dst, tmp.data(), n, cudaMemcpyHostToDevice));
        };
        loadPlane(g, sharedBytes);
        loadPlane(u, sharedBytes);
        bool seen[256]{};
        for (int t=0; t<width; t++) {
            Row &r = rows[t];
            CHECK(cudaMemcpy(x+t*2048, r.x, sizeof(r.x), cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(ids+t*8, r.ids, sizeof(r.ids), cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(peer+t*8, r.peer, sizeof(r.peer), cudaMemcpyHostToDevice));
            for (int k=0; k<8; k++) {
                int id = r.ids[k], j = t*8+k, mate = width==1 ? j : r.peer[k];
                require(id>=0 && id<bank.slots, "bad slot");
                if (mate>=0) {
                    require(mate<8*width && rows[mate/8].ids[mate%8]==id, "bad peer");
                    require(!active[j] && !active[mate], "duplicate peer");
                    active[j] = active[mate] = true;
                }
                if (seen[id]) continue;
                seen[id] = true;
                Byte *p = bank.base + size_t(id)*bank.gate;
                loadPlane(p, bank.gate);
                loadPlane(p + bank.offset(1, bank.slots), bank.gate);
            }
        }
    }

    void prepare(cudaStream_t s) {
        // Preserve cold results from the other stream. Poison everything the
        // main stream owns, including both members of each hot pair.
        for (int t=0; t<positions; t++) {
            float initial[4608];
            memcpy(initial, rows[t].y, sizeof(initial));
            for (int k=0; k<9; k++)
                if (k==8 || active[8*t+k]) memset(initial+512*k, 255, 512*sizeof(float));
            CHECK(cudaMemcpyAsync(y+9216*t, initial, sizeof(initial), cudaMemcpyHostToDevice, s));
            CHECK(cudaStreamSynchronize(s));
        }
    }
    void check() {
        for (int t=0; t<positions; t++) {
            float result[4608];
            CHECK(cudaMemcpy(result, y+9216*t, sizeof(result), cudaMemcpyDeviceToHost));
            require(!memcmp(result, rows[t].y, sizeof(result)), "gate output mismatch");
        }
    }

    void run(int arm, cudaStream_t s) {
        bool four = bank.gate==589824;
#define RUN(NS)                                                                                              \
    if (positions==1 && four)                                                                                \
        NS singleGate<Q4K,128,8,4,20><<<1152,128,0,s>>>(bank,g,u,x,y,ids);                                    \
    else if (positions==1)                                                                                   \
        NS singleGate<Q5K,128,8,8,18><<<1152,128,0,s>>>(bank,g,u,x,y,ids);                                    \
    else if (four)                                                                                           \
        NS tiledGate<Q4K,128,8,4,17,2,1,8,2,0,false,true>                                                     \
            <<<dim3(128,17),128,0,s>>>(bank,g,u,x,y,ids,peer,16);                                            \
    else                                                                                                     \
        NS tiledGate<Q5K,128,8,8,17,1,0,8,0,0,false,true>                                                     \
            <<<dim3(128,18),128,0,s>>>(bank,g,u,x,y,ids,peer,16)
        switch (arm) {
            case 0: RUN(::); break;
            case 1: RUN(cg::); break;
            case 2: RUN(cs::); break;
            case 3: RUN(bypass::); break;
        }
#undef RUN
    }
};

void measure(Arena &a, int turn, int width, const string &mode, cudaStream_t s) {
    a.used = 0;
    vector<Sample> samples(40);
    std::ifstream in("results/gates170/"+std::to_string(turn)+"-"+std::to_string(width)+".bin",
                     std::ios::binary);
    int step;
    in.read(reinterpret_cast<char *>(&step), sizeof(step));
    require(in.good() && step>=100, "missing gate record");
    for (auto &p : samples) p.load(a, in, width);
    require(in.peek()==EOF, "unexpected extra data");
    cudaGraphExec_t graphs[4]{};
    for (int arm=0; arm<4; arm++) {
        for (auto &p : samples) p.prepare(s);
        cudaGraph_t graph;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (auto &p : samples) p.run(arm, s);
        CHECK(cudaStreamEndCapture(s, &graph));
        CHECK(cudaGraphInstantiate(&graphs[arm], graph, 0));
        CHECK(cudaGraphDestroy(graph));
        CHECK(cudaGraphLaunch(graphs[arm], s));
        CHECK(cudaStreamSynchronize(s));
        for (auto &p : samples) p.check();
    }
    if (mode=="profile") {
        CHECK(cudaProfilerStart());
        for (int arm=0; arm<4; arm++) {
            for (int size : {589824,720896}) {
                auto p = std::find_if(samples.begin(), samples.end(),
                                      [=](const Sample &p) { return p.bank.gate==size; });
                require(p!=samples.end(), "missing format");
                p->run(arm, s);
            }
        }
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaProfilerStop());
    } else if (mode!="check") {
        constexpr int square[4][4] = {{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
        constexpr int reps = 6;
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        for (int pass=-4; pass<16; pass++) {
            for (int order=0; order<4; order++) {
                int arm = square[(pass+4)%4][mode=="forward" ? order : 3-order];
                CHECK(cudaEventRecord(start,s));
                for (int i=0; i<reps; i++) CHECK(cudaGraphLaunch(graphs[arm],s));
                CHECK(cudaEventRecord(stop,s));
                CHECK(cudaEventSynchronize(stop));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,start,stop));
                printf("%s,%d,%d,%d,%d,%d,%d,%d,%.6f\n",mode.c_str(),turn,step,width,pass,order,arm,reps,ms);
            }
        }
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
    }
    for (auto graph : graphs) CHECK(cudaGraphExecDestroy(graph));
}
}

int main(int argc, char **argv) try {
    require(argc==2, "usage: replay_gate forward|reverse|check|profile");
    string mode = argv[1];
    require(mode=="forward" || mode=="reverse" || mode=="check" || mode=="profile", "invalid mode");
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    constexpr size_t pool = size_t(15)<<30;
    require(free>=pool+(640<<20), "insufficient headroom");
    Arena a;
    a.alloc(pool);
    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));
    if (mode=="forward" || mode=="reverse") puts("mode,turn,step,width,pass,order,arm,reps,ms");
    for (int i=0; i<(mode=="profile" ? 2 : 8); i++) {
        int j = mode=="reverse" ? 7-i : i;
        measure(a,j/2,1+j%2,mode,s);
    }
    CHECK(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
