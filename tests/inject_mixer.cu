// Keep an updated residual for the next layer while supplying the FFN
// mixer directly. Test different amounts of branch reuse per thread.
#include "mixer_weights.cuh"
#include <cuda_profiler_api.h>
#include <random>

namespace packed_norm {
constexpr int cases = 4, batchCount = 8, fence = 32;
struct Buffers { F res, low; };

void step(int arm, int b, Buffers a, const WeightsView &w, C delta, F normalized, F scratch, F output) {
    if (!arm) {
        inject<<<dim3(32,b),256>>>(a.res,delta,a.low);
        return applyFolded(nullptr,b,a.res,w.norm,w.down,w.up,normalized,a.low,scratch,output);
    }
    auto packed = reinterpret_cast<float4 *>(normalized);
    if (arm==1)
        return applyInjected(nullptr,b,a.res,delta,w.norm,w.down,w.up,normalized,a.low,scratch,output);
    if (arm==2)
        injectPacked<2><<<b/2,256>>>(a.res,delta,a.low,w.norm,packed);
    else
        injectPacked<4><<<b/4,256>>>(a.res,delta,a.low,w.norm,packed);
    downActivated<<<dim3(1,b/8,17),128>>>(w.down,packed,a.low,scratch);
    upCombined<<<dim3(width/4,b/16),128>>>(w.up,reinterpret_cast<float4 *>(scratch),normalized,output);
}

void measureInjection(Weights &model, int seed, int b, bool capture) {
    Arena arena;
    arena.alloc(192*MiB);
    WeightsView w[cases];
    loadMixers(model,arena,w,true);
    int n = b*features, l = b*260, m = b*width;
    auto buf = [&](int size) { return arena.get<float>(size+fence); };
    F source = buf(n), gains = buf(l), delta = buf(m);
    F normalized = buf(n), scratch = buf(b*256), out = buf(m);
    Buffers slots[batchCount];
    for (auto &a: slots) a = {buf(n),buf(l)};
    std::mt19937 random(seed+b);
    auto fill = [&](F ptr,int size,float scale) {
        vector<float> data(size);
        for (float &x: data) x = (int(random()%50001)-25000)*scale;
        if (ptr==source || ptr==delta) std::fill_n(data.begin(),width,0.f);
        if (ptr==source) for (int i=width;i<width*2;++i) data[i] *= .00001f;
        if (ptr==gains) {
            // Ignore non-gain columns in injection. The product replaces all 260.
            for (int t=0; t<b; ++t) std::fill_n(&data[t*260],256,NAN);
        }
        CHECK(cudaMemcpy(ptr,data.data(),size*4,cudaMemcpyHostToDevice));
    };
    fill(source,n,1.f/13713.f);
    fill(gains,l,1.f/1024.f);
    fill(delta,m,1.f/22222.f);
    auto reset = [&](Buffers a) {
        CHECK(cudaMemcpyAsync(a.res,source,n*4,cudaMemcpyDeviceToDevice));
        CHECK(cudaMemcpyAsync(a.low,gains,l*4,cudaMemcpyDeviceToDevice));
    };
    Buffers a = slots[0];
    F ptr[] = {a.res,normalized,a.low,scratch,out};
    int lengths[] = {n,n,l,b*256,m};
    int total = 2*n+l+b*256+m;
    for (int k=0; k<cases; ++k) {
        vector<float> ref;
        for (int arm=0; arm<cases; ++arm) {
            for (int j=0; j<5; ++j) CHECK(cudaMemset(ptr[j],255,(lengths[j]+fence)*4));
            reset(a);
            step(arm,b,a,w[k],delta,normalized,scratch,out);
            vector<float> actual;
            for (int j=0; j<5; ++j) {
                vector<float> host(lengths[j]+fence);
                CHECK(cudaMemcpy(host.data(),ptr[j],host.size()*4,cudaMemcpyDeviceToHost));
                for (int t=lengths[j]; t<lengths[j]+fence; ++t) {
                    unsigned word;
                    memcpy(&word,&host[t],4);
                    require(word==~0u,"injection fence");
                }
                host.resize(lengths[j]);
                for (float x: host) require(std::isfinite(x),"incomplete injection");
                actual.insert(actual.end(),host.begin(),host.end());
            }
            require(actual.size()==size_t(total),"injection span");
            if (!arm) ref.swap(actual);
            else require(!memcmp(ref.data(),actual.data(),total*4),"injection mismatch");
        }
    }
    if (capture) {
        for (auto slot: slots) reset(slot);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStart());
        for (int arm=0; arm<cases; ++arm) step(arm,b,slots[arm],w[0],delta,normalized,scratch,out);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int pass=-2; pass<20; ++pass) {
        for (int j=0; j<cases; ++j) {
            int arm = (seed+pass)%2 ? cases-1-j : j;
            for (auto slot: slots) reset(slot);
            CHECK(cudaEventRecord(begin));
            for (int k=0; k<batchCount; ++k)
                step(arm,b,slots[k],w[k%cases],delta,normalized,scratch,out);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            if (pass>=0)
                printf("%d,%d,%d,%d,%d,%d,%.6f\n",seed,b,pass,arm,j,total,ms/batchCount);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc,char **argv) try {
    require(argc==2 || (argc==3 && string(argv[2])=="profile"),"usage: inject_mixer seed [profile]");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    int seed = std::stoi(argv[1]);
    puts("seed,batch,pass,arm,order,exact,ms");
    packed_norm::measureInjection(model,seed,256,argc==3);
    if (argc==2) packed_norm::measureInjection(model,seed,240,false);
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
