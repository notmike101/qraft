#include "../src/dflash.cuh"
#include <functional>
using namespace proposal;
struct Test {
    Arena arena;
    F q, k, v, pastK, pastV, raw, out, scratch;
    int2 *args;
    static constexpr int rows = 10240;
    Test() {
        arena.alloc(32 * MiB);
        q = arena.get<float>(128 * 128);
        k = arena.get<float>(8 * 256);
        v = arena.get<float>(8 * 256);
        pastK = arena.get<float>(rows * 256);
        pastV = arena.get<float>(rows * 256);
        raw = arena.get<float>(128 * 2056);
        out = arena.get<float>(128 * 128);
        std::mt19937 rng(4567);
        vector<float> temp(arena.used / 4);
        for (auto &f : temp)
            f = (int(rng() % 8191) - 4095) / 2017.f;
        CHECK(cudaMemcpy(arena.data, temp.data(), arena.used, cudaMemcpyHostToDevice));
        scratch=arena.get<float>(16*16384);
        args = arena.get<int2>(1);
    }
    void offset(int pos) {
        int2 a = make_int2(0, pos);
        CHECK(cudaMemcpy(args, &a, sizeof(a), cudaMemcpyHostToDevice));
    }
    void dots() { dotScores<<<dim3(16, 128), 256>>>(q, k, pastK, raw, args); }
    void values() { gatherValues<<<128, 256>>>(raw, v, pastV, out, args); }
    template <int H, int W, int X> void grouped() {
        groupDots<H, W><<<dim3(X, 128 / H), 32 * W>>>(q, k, pastK, raw, args);
    }
    vector<float> read(F ptr, int n) {
        vector<float> result(n);
        CHECK(cudaMemcpy(result.data(), ptr, n * 4, cudaMemcpyDeviceToHost));
        return result;
    }
    using Op = std::pair<string, std::function<void()>>;
    float measure(Op &op, int loops) {
        cudaEvent_t a, b;
        CHECK(cudaEventCreate(&a));
        CHECK(cudaEventCreate(&b));
        op.second();
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < loops; i++)
            op.second();
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        CHECK(cudaEventDestroy(a));
        CHECK(cudaEventDestroy(b));
        return 1000 * ms / loops;
    }
    void run(bool profile) {
        vector<Op> d={{"simt",[&]{grouped<8,4,64>();}}};
#define DOT(W,U) d.push_back({#W "x" #U,[&]{windowDots<W,U><<<dim3((129+W-1)/W,16),W*32>>>(q,k,pastK,raw,args);}})
        DOT(2,4);DOT(2,16);DOT(4,4);DOT(4,8);DOT(4,16);DOT(8,4);DOT(8,16);
        auto tc=[&]{windowDots<4,16><<<dim3(33,16),128>>>(q,k,pastK,raw,args);};
        vector<Op> g={{"simt",[&]{grouped<8,4,64>();values();}},{"dots",[&]{tc();values();}}};
#define VAL(W,U,P) g.push_back({#W "x" #U "x" #P,[&]{tc();runWindowValues<W,U,P>(0,raw,v,pastV,scratch,out,args);}})
        VAL(4,4,1);VAL(8,8,1);VAL(16,8,1);VAL(8,4,2);VAL(4,8,4);VAL(8,8,4);
        VAL(4,4,8);VAL(8,4,8);VAL(4,8,8);VAL(4,4,16);VAL(8,8,2);VAL(2,8,8);
        for(int pos:{0,1,7,61,504,2050,8191}) {
            offset(pos);
            d[0].second();values();
            auto scores=read(raw,128*2056),gold=read(out,128*128);
            double worst=0;
            for(auto paths:{&d,&g}) for(auto &op:*paths) {
                bool score=paths==&d;
                CHECK(cudaMemset(raw,255,128*2056*4));
                CHECK(cudaMemset(out,255,128*128*4));
                op.second();
                auto current=read(score?raw:out,score?128*2056:128*128);
                auto &ref=score?scores:gold;
                double err=0,energy=0;
                for(size_t i=0;i<ref.size();i++) {
                    if(score && i%2056>=2055-i/2056/16) {
                        require(std::isnan(current[i]),"invalid score write");
                        continue;
                    }
                    require(std::isfinite(current[i]),"nonfinite");
                    double diff=double(current[i])-ref[i];
                    err+=diff*diff;
                    energy+=double(ref[i])*ref[i];
                }
                double rel=sqrt(err/energy);
                worst=std::max(worst,rel);
                require(rel<.003,"relative error "+op.first+" "+std::to_string(rel));
            }
            printf("offset=%d worst=%.8f paths=%zu\n",pos,worst,d.size()+g.size());
        }
        if(profile) {
            CHECK(cudaProfilerStart());
            for(auto &op:g) op.second();
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
            return;
        }
        for(int pass=0;pass<10;pass++) {
            for(auto paths:{&d,&g}) {
                for(auto &op:*paths)
                    printf("%d %s %s %.4f\n",pass,paths==&d?"scores":"both",op.first.c_str(),measure(op,96));
                std::reverse(paths->begin(),paths->end());
            }
        }
    }
};
int main(int argc, char **argv) try {
    Test test;
    test.run(argc > 1);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}

