// Run the full 512-position down projection against raw GGUF weights,
// with both real route lists and the limits of the split scheduler.
#include "../src/engine.cuh"
#include "../src/host_pack.h"
#include <random>

namespace {
#ifdef FOUR_CHUNKS
using Window = FourGroups;
constexpr int batch = 1024, finalStart = 191232;
#else
using Window = Groups;
constexpr int batch = 512, finalStart = 191744;
#endif
constexpr int traceLength65 = 192574, slots = 8*batch, guard = 32;
constexpr int output = slots*2048, staging = (Window::longRows+256)*512*4;
static_assert(staging <= (batch==512 ? 256*12288 : 20*MiB/sizeof(float)));

template<int T>
void checkWindow(Weights &model, const vector<Byte> &trace, int layer) {
    constexpr int stride = T==Q5K ? 352 : 420;
    auto t = model.a.tensors.at("blk."+std::to_string(layer)+".ffn_down_exps.weight");
    require(t.type==T && t.cols==512 && t.rows==2048 && t.bytes==256*2048*stride,"down shape");
    Arena arena;
    arena.alloc(700*MiB);
    auto raw = arena.get<Byte>(t.bytes), packed = arena.get<Byte>(t.bytes);
    CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
    vector<Byte> host(t.bytes);
    if constexpr (T==Q6K)
        packSignedSix(host.data(),t.host,t.bytes/6720);
    else
        packHostBlocks<true>(host.data(),t.host,t.bytes/176);
    CHECK(cudaMemcpy(packed,host.data(),t.bytes,cudaMemcpyHostToDevice));
    auto g = arena.get<Window>(1);
    int *ids = arena.get<int>(slots);
    auto gate = arena.get<float>(slots*512), up = arena.get<float>(slots*512);
    auto temp = arena.get<float>(staging+guard), y = arena.get<float>(output+guard);
    vector<int> routes(slots);
    vector<float> input(slots*512), ref(output+guard), test(output+guard);
    for (int pos : {0,68864,132352,176128,finalStart,-1,-2,-3,-4}) {
        for (int i=0; i<batch; ++i) {
            bool used[256] = {};
            for (int j=0; j<8; ++j) {
                // First 32 or 160 tokens visit each expert once or five
                // times. The remaining tokens cycle in waves of eight.
                int idx = i*8+j;
                int id = pos >= 0 ? trace[8*(traceLength65*layer+pos)+idx] :
                         pos == -1 ? j : pos == -2 ? idx%256 :
                         idx < (pos==-3 ? 256 : 1280) ? idx%256 : ((i/8)*8+j)%256;
                require(!used[id],"route collision");
                used[id] = true;
                routes[idx] = id;
            }
        }
        CHECK(cudaMemcpy(ids,routes.data(),slots*4,cudaMemcpyHostToDevice));
        CHECK(cudaMemset(g->count,0,sizeof(g->count)));
        distribute<<<slots/256,256>>>(g,ids,slots);
        scheduleTails<<<1,256>>>(g);
        auto list = std::make_unique<Window>();
        CHECK(cudaMemcpy(list.get(),g,sizeof(Window),cudaMemcpyDeviceToHost));
        require(list->used<=batch+96 && list->shortCount<=256 &&
                list->used+list->shortCount<=batch+224,"split list overflow");
        if (pos == -3) require(list->used==batch-32 && list->shortCount==256,"tail list boundary");
        if (pos == -4) require(list->used==batch+96 && !list->shortCount,"long list boundary");
        std::mt19937 gen(65+pos+layer);
        for (auto ptr : {gate,up}) {
            for (float &v : input) v=(int(gen()%20379)-10189)/3611.f;
            CHECK(cudaMemcpy(ptr,input.data(),input.size()*4,cudaMemcpyHostToDevice));
        }
        CHECK(cudaMemset(y,255,ref.size()*4));
        CHECK(cudaMemcpy(temp,gate,input.size()*4,cudaMemcpyDeviceToDevice));
        swiglu<<<16*batch,256>>>(temp,up);
        launchSplit<T,true>(nullptr,g,raw,temp,y,512,2048,stride,true,batch);
        CHECK(cudaMemcpy(ref.data(),y,ref.size()*4,cudaMemcpyDeviceToHost));
        for (int i=0; i<output; ++i) require(std::isfinite(ref[i]),"missing down result");
        for (int i=output; i<output+guard; ++i) require(std::isnan(ref[i]),"raw output overrun");
        CHECK(cudaMemset(y,255,test.size()*4));
        CHECK(cudaMemset(temp,255,(staging+guard)*4));
        launchZippedDown<T>(nullptr,g,packed,gate,up,temp,y,batch);
        CHECK(cudaMemcpy(test.data(),y,test.size()*4,cudaMemcpyDeviceToHost));
        require(!memcmp(test.data(),ref.data(),test.size()*4),"down mismatch");
        unsigned fence[guard];
        CHECK(cudaMemcpy(fence,temp+staging,sizeof(fence),cudaMemcpyDeviceToHost));
        for (auto v : fence) require(v==~0u,"activation overrun");
        printf("%d,%d,%d,%d,%d,%d\n",layer,T==Q5K?5:6,pos,list->used,list->shortCount,output);
    }
}
}

int main() try {
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    vector<Byte> trace(traceLength65*40*8);
    std::ifstream f("results/v64-route.bin",std::ios::binary);
    f.read(reinterpret_cast<char *>(trace.data()),trace.size());
    require(f.good() && f.peek()==EOF,"invalid route file");
    puts("layer,bits,start,regular,tails,exact");
    checkWindow<Q5K>(model,trace,0);
    checkWindow<Q6K>(model,trace,25);
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
