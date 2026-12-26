#include "../src/engine.cuh"
#include "../src/host_pack.h"
#include <random>
#include <cuda_profiler_api.h>

int main(int argc, char **) try {
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free > 20ull * 1024 * MiB, "GPU busy");
    Weights weights("C:/models/Qwen4-35B-A3B");
    Arena mem;
    mem.alloc(620 * MiB);
    constexpr int extent = 860160 * 256;
    auto packed = mem.get<Byte>(extent), raw = mem.get<Byte>(extent);
    auto ctrl = mem.get<Directory>(1);
    auto groups = mem.get<Groups>(1);
    auto ids = mem.get<int>(256 * 8);
    auto x = mem.get<float>(256 * 8 * 512);
    auto y = mem.get<float>(256 * 8 * 2048);
    Directory d{};
    for (int i=0;i<256;i++) d.slot[i]=i;
    CHECK(cudaMemcpy(ctrl,&d,sizeof(d),cudaMemcpyHostToDevice));
    std::mt19937 rng(111);
    vector<float> input(256*8*512);
    for(auto &v:input) v=(int(rng()%5001)-2500)*.0004f;
    CHECK(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
    vector<Byte> host(extent), ref(extent);
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for(int l:{0,25,39}) {
        auto &t=weights.a.tensors.at("blk."+std::to_string(l)+".ffn_down_exps.weight");
        if(t.type != Q6K) continue;
        require(t.bytes==extent, "Q6 down bytes");
        CHECK(cudaMemcpy(raw,t.host,extent,cudaMemcpyHostToDevice));
        Bank bank{raw,packed,0,860160,256};
        // Gate stride zero redirects plane 2 to the base. Use in-place conversion on a copy.
        CHECK(cudaMemcpy(packed,raw,extent,cudaMemcpyDeviceToDevice));
        loadPackedBank<true,true,true><<<dim3(8,256,3),128>>>(bank,ctrl,true);
        CHECK(cudaMemcpy(ref.data(),packed,extent,cudaMemcpyDeviceToHost));
        double begin=now();
        packHostSix(host.data(),t.host,extent/6720);
        printf("layer %d host ms %.3f\n",l,(now()-begin)*1000);
        require(host==ref,"host layout diverged");
        for(int b:{240,256}) {
            vector<int> routes;
            for(int t=0;t<b;t++) {
                int seen[256]={};
                for(int j=0;j<8;j++) {
                    int pick;
                    do {pick=rng()%((j<3)?32:256);} while(seen[pick]);
                    seen[pick]=1;
                    routes.push_back(pick);
                }
            }
            CHECK(cudaMemcpy(ids,routes.data(),routes.size()*4,cudaMemcpyHostToDevice));
            CHECK(cudaMemset(groups->count,0,sizeof(groups->count)));
            distribute<<<(b*8+255)/256,256>>>(groups,ids,b*8);
            scheduleTails<<<1,256>>>(groups);
            auto run=[&](int arm) {
                if(arm) launchSplit<Q6K,true,3>(nullptr,groups,packed,x,y,512,2048,420,true,b);
                else launchSplit<Q6K,true>(nullptr,groups,raw,x,y,512,2048,420,true,b);
            };
            vector<float> expected(b*8*2048), result(expected.size());
            for(int arm:{0,1}) {
                CHECK(cudaMemset(y,arm?255:254,expected.size()*4));
                run(arm);
                CHECK(cudaMemcpy(arm?result.data():expected.data(),y,expected.size()*4,cudaMemcpyDeviceToHost));
            }
            require(!memcmp(result.data(),expected.data(),expected.size()*4),"incorrect grouped down");
            printf("exact layer=%d batch=%d bytes=%d values=%zu\n",l,b,extent,expected.size());
            if(argc>1 && b==256) {
                CHECK(cudaProfilerStart());
                run(0); run(1);
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaProfilerStop());
                return 0;
            }
            vector<double> times[2];
            for(int pass=-1;pass<9;pass++)
                for(int step=0;step<2;step++) {
                    int arm=step^(pass&1);
                    CHECK(cudaEventRecord(start));
                    for(int i=0;i<40;i++) run(arm);
                    CHECK(cudaEventRecord(stop));
                    CHECK(cudaEventSynchronize(stop));
                    float ms;
                    CHECK(cudaEventElapsedTime(&ms,start,stop));
                    if(pass>=0) times[arm].push_back(ms/40);
                }
            for(auto &a:times) std::sort(a.begin(),a.end());
            printf("median layer=%d batch=%d raw=%.6f packed=%.6f\n",l,b,times[0][4],times[1][4]);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
