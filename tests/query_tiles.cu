// Replay private QSA selections with deterministic numeric inputs. The
// prefill combine and production tile body stay identical for all arms.
#include "../src/engine.cuh"
#include "balanced_order.cuh"
#include <cuda_profiler_api.h>
#include <fstream>
#include <random>

namespace {
constexpr int batch = 256, cap = 200960, chunks = 33, fence = 64;
constexpr int parts = batch*16*chunks*258, outputs = batch*4096;
struct Data {
    Input *tokens;
    int *ids;
    Cache cache;
    F q, partial, out;
};

__global__ void fillKV(half *kv, unsigned seed) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    unsigned v = i*1664525u + seed;
    v = (v ^ (v>>15))*22695477u+1;
    kv[i] = __float2half(float(int(v>>16)-32768)/16384);
}

template<int Group>
__global__ void nearby(const Input *in, C q, Cache c, const int *ids, F partial, int count) {
    // The same head pairs share KV, then the neighboring queries visit
    // the same split. Each output slot still has exactly one producer.
    static_assert(batch%Group==0);
    int h = (blockIdx.x%4)*4, t = blockIdx.z*Group+blockIdx.x/4;
#ifdef QRAFT_SIGNED_SPLIT_PROBE
    int split = blockIdx.y;
#else
    unsigned split = blockIdx.y;
#endif
    attentionGroup<4,false,16,1>(in,q,c,ids,partial,count,h,t,split);
}

template<int Group> void tile(Data d) {
    if constexpr (Group==1)
        attendTile<4,false,16,1><<<dim3(chunks,4,batch),256>>>
            (d.tokens,d.q,d.cache,d.ids,d.partial,chunks);
    else
        nearby<Group><<<dim3(4*Group,chunks,batch/Group),256>>>
            (d.tokens,d.q,d.cache,d.ids,d.partial,chunks);
}

#ifdef QRAFT_VALUE_LIMITS
// Keep both dense implementations in the timed binary and test the
// register constraint independently of the dense-only specialization.
__global__ void __launch_bounds__(256,2)
boundedValues(const Input *in, C q, Cache c, const int *ids, F partial) {
    value_quads::quadBody<0>(in,q,c,ids,partial);
}

__global__ void denseValues(const Input *in, C q, Cache c, const int *ids, F partial) {
    value_quads::quadBody<0,true>(in,q,c,ids,partial);
}
#endif

void run(Data d,int arm) {
#ifdef QRAFT_VALUE_LIMITS
    if (!arm) value_pairs::launch<0>(d.tokens,d.q,d.cache,d.ids,d.partial,batch);
    else if (arm==1) value_quads::launch<0>(d.tokens,d.q,d.cache,d.ids,d.partial,batch);
    else if (arm==2) boundedValues<<<dim3(9,4,batch),256>>>(d.tokens,d.q,d.cache,d.ids,d.partial);
    else denseValues<<<dim3(9,4,batch),256>>>(d.tokens,d.q,d.cache,d.ids,d.partial);
#elif defined(QRAFT_VALUE_QUADS)
    if (!arm) value_pairs::launch<0>(d.tokens,d.q,d.cache,d.ids,d.partial,batch);
    else if (arm==1) value_quads::launch<1>(d.tokens,d.q,d.cache,d.ids,d.partial,batch);
    else if (arm==2) value_quads::launch<2>(d.tokens,d.q,d.cache,d.ids,d.partial,batch);
    else value_quads::launch<3>(d.tokens,d.q,d.cache,d.ids,d.partial,batch);
#elif defined(QRAFT_VALUE_PAIRS)
    if (!arm) tile<1>(d);
    else if (arm==1) value_pairs::launch<1>(d.tokens,d.q,d.cache,d.ids,d.partial,batch);
    else if (arm==2) value_pairs::launch<2>(d.tokens,d.q,d.cache,d.ids,d.partial,batch);
    else value_pairs::launch<3>(d.tokens,d.q,d.cache,d.ids,d.partial,batch);
#else
#ifdef QRAFT_WIDE_TILES
    constexpr int group = 16;
#else
    constexpr int group = 2;
#endif
    if (!arm) tile<1>(d);
    else if (arm==1) tile<group>(d);
    else if (arm==2) tile<group*2>(d);
    else tile<group*4>(d);
#endif
    combine<><<<dim3(16,batch),256>>>(d.tokens,d.q,d.partial,chunks,d.out);
}

void check(Data d,int arm,vector<unsigned> &gold) {
    CHECK(cudaMemset(d.partial,255,(parts+fence)*4));
    CHECK(cudaMemset(d.out,255,(outputs+fence)*4));
    run(d,arm);
    CHECK(cudaGetLastError());
    vector<unsigned> trial(gold.size());
    CHECK(cudaMemcpy(trial.data(),d.partial,(parts+fence)*4,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(trial.data()+parts+fence,d.out,(outputs+fence)*4,cudaMemcpyDeviceToHost));
    if (arm) {
        require(trial==gold,"partial, output or guard mismatch");
        return;
    }
    gold.swap(trial);
    auto finite = [](unsigned v) { return (v&0x7f800000)!=0x7f800000; };
    for (int i=0;i<parts;i++) {
        bool unused = (i/(16*chunks*258))%4==3 && (i/258)%chunks==32;
        if (!(unused ? gold[i]==~0u : finite(gold[i]))) throw std::runtime_error("partial coverage");
    }
    for (int i=0;i<outputs;i++) if (!finite(gold[parts+fence+i])) throw std::runtime_error("incomplete output");
    for (int i=0;i<fence;i++)
        require(gold[parts+i]==~0u && gold[parts+fence+outputs+i]==~0u,"guard");
}

void load(Data d,int pos,int layer) {
    string path = "results/selection93/"+std::to_string(pos)+"-"+std::to_string(layer)+".bin";
    std::ifstream file(path,std::ios::binary);
    vector<int> blocks(batch*512), seen((pos+batch)/4,-1);
    file.read(reinterpret_cast<char *>(blocks.data()),blocks.size()*4);
    require(file.good() && file.peek()==EOF && pos+batch<=cap && pos%4==0,"bad selection file");
    vector<Input> queries(batch);
    for (int t=0;t<batch;t++) {
        queries[t].pos = pos+t;
        for (int j=0;j<512;j++) {
            int k = blocks[t*512+j];
            require(k>=0 && k<(pos+t+1)/4 && seen[k]!=t,"bad selection");
            seen[k] = t;
        }
    }
    CHECK(cudaMemcpy(d.tokens,queries.data(),batch*sizeof(Input),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d.ids,blocks.data(),blocks.size()*4,cudaMemcpyHostToDevice));
}
}

int main(int argc,char **argv) try {
    require(argc==2 || argc==3,"usage: query_tiles seed [profile|memcheck]");
    int seed = std::stoi(argv[1]);
    bool profile = argc==3 && string(argv[2])=="profile";
    bool memcheck = argc==3 && string(argv[2])=="memcheck";
    require(argc==2 || profile || memcheck,"unknown mode");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"busy GPU");
    Arena arena;
    arena.alloc(576*MiB);
    Data d{};
    d.cache.kv = arena.get<half>(cap*1024);
    d.tokens = arena.get<Input>(batch);
    d.ids = arena.get<int>(batch*512);
    d.q = arena.get<float>(batch*8192);
    d.partial = arena.get<float>(parts+fence);
    d.out = arena.get<float>(outputs+fence);
    fillKV<<<cap*4,256>>>(d.cache.kv,seed);
    std::mt19937 rng(seed);
    vector<float> q(batch*8192);
    for (auto &v:q) v = (int(rng()%16385)-8192)/3921.f;
    CHECK(cudaMemcpy(d.q,q.data(),q.size()*4,cudaMemcpyHostToDevice));
    vector<unsigned> gold(parts+outputs+2*fence);
    balanced_order::Clocks clocks;
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    puts("seed,token,layer,partial,output,pass,slot,arm,us,before_mhz,after_mhz");
    for (int pos:{3072,38400,76800,82944,116736,148992,155136,175104,190464}) {
        for (int l=3;l<40;l+=4) {
            if (memcheck && !(pos==190464 && l==39)) continue;
            if (profile && !((pos==38400 || pos==116736 || pos==190464) && (l==3 || l==19 || l==39))) continue;
            load(d,pos,l);
            for (int arm=0;arm<4;arm++) check(d,arm,gold);
            auto print = [&](int p,int slot,int arm,float us,unsigned a,unsigned b) {
                printf("%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%u,%u\n",seed,pos,l,parts-64*16*258,outputs,
                       p,slot,arm,us,a,b);
            };
            if (profile || memcheck) {
                if (profile) {
                    CHECK(cudaProfilerStart());
                    for (int i=0;i<4;i++) run(d,i);
                    CHECK(cudaDeviceSynchronize());
                    CHECK(cudaProfilerStop());
                }
                for (int i=0;i<4;i++) print(-1,i,i,0,0,0);
            } else {
                for (int p=-1;p<12;p++) for (int j=0;j<4;j++) {
                    int arm = balanced_order::choose(p,j,seed);
                    unsigned before = clocks.sm();
                    CHECK(cudaEventRecord(begin));
                    for (int rep=0;rep<3;rep++) run(d,arm);
                    CHECK(cudaEventRecord(end));
                    CHECK(cudaEventSynchronize(end));
                    unsigned after = clocks.sm();
                    float ms;
                    CHECK(cudaEventElapsedTime(&ms,begin,end));
                    if (p>=0) print(p,j,arm,ms*1000/3,before,after);
                }
            }
            fflush(stdout);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
