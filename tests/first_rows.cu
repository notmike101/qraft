// Exact within-chunk reuse for the first GDN input projection only.
#include "mixer_weights.cuh"
#include "../src/first_rows.cuh"
#include <cuda_profiler_api.h>
#include <chrono>
#include <random>

namespace first_rows {
constexpr int guard=64, scratchSize=batch*16384;

__global__ void compare(C orig,C candidate,int *bad) {
    int i=blockIdx.x*256+threadIdx.x;
    if (!isfinite(orig[i]) || __float_as_uint(orig[i])!=__float_as_uint(candidate[i]))
        atomicExch(bad,1);
}

struct Trial {
    Arena a;
    cudaStream_t stream;
    cudaGraphExec_t graphs[3];
    cudaEvent_t start,end;
    B weights;
    F input, scratch, out[3], res, low, normalized, ple;
    Input *tokens;
    int *bad;
    packed_norm::WeightsView mix[4];
    double setup[3];

    Trial(Weights &model) {
        a.alloc(256*MiB);
        packed_norm::loadMixers(model,a,mix,false,true);
        auto t=model.a.tensors.at("blk.0.attn_qkv_gate.weight");
        require(t.type==Q8 && t.cols==n && t.rows==m && t.bytes==size_t(n)*m/32*34,"projection shape");
        auto raw=a.get<Byte>(t.bytes), dst=a.get<Byte>(t.bytes);
        CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
        packQ8<<<n*m/1024,256>>>(raw,dst,n*m/128);
        weights=dst;
        tokens=a.get<Input>(batch);
        res=a.get<float>(batch*8192);
        low=a.get<float>(batch*260);
        normalized=a.get<float>(batch*8192);
        ple=a.get<float>(batch*n);
        input=a.get<float>(packed);
        scratch=a.get<float>(scratchSize+guard);
        for (F &p:out) p=a.get<float>(outputs+guard);
        bad=a.get<int>(1);
        CHECK(cudaMemset(bad,0,sizeof(int)));
        CHECK(cudaMemset(scratch+scratchSize,255,guard*4));
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&end));
        for (int arm=0;arm<3;++arm) {
            using Clock=std::chrono::steady_clock;
            auto begin=Clock::now();
            cudaGraph_t g;
            CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            if (arm==0) zipProjection<n,4,4,16,4,3,4>(stream,weights,input,out[0],scratch,m,batch);
            if (arm==1) apply<false>(stream,weights,input,out[1],scratch);
            if (arm==2) apply<true>(stream,weights,input,out[2],scratch);
            CHECK(cudaStreamEndCapture(stream,&g));
            size_t nodes=0;
            CHECK(cudaGraphGetNodes(g,nullptr,&nodes));
            require(nodes==size_t(arm?5:2),"projection graph");
            CHECK(cudaGraphInstantiate(&graphs[arm],g,0));
            CHECK(cudaGraphDestroy(g));
            setup[arm]=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
        }
    }

    ~Trial() {
        for (auto g:graphs) cudaGraphExecDestroy(g);
        cudaEventDestroy(start);
        cudaEventDestroy(end);
        cudaStreamDestroy(stream);
    }

    void prepare(Weights &model,const int *ids,int pos) {
        vector<Input> host(batch);
        for (int i=0;i<batch;++i) {
            require(ids[i]>=0 && ids[i]<248320,"token id");
            host[i].pos=pos+i;
            memcpy(host[i].token,model.embed->host+1152ull*ids[i],1152);
        }
        // Only the token table contributes to this layer. PLE is separate
        // and has no consumer until layer 1. Never feed the staged rows to it.
        CHECK(cudaMemcpyAsync(tokens,host.data(),batch*sizeof(Input),cudaMemcpyHostToDevice,stream));
        expand<<<dim3(8,batch),256,0,stream>>>(tokens,res,ple,nullptr);
        auto &w=mix[0];
        packed_norm::applyFolded(stream,batch,res,w.norm,w.down,w.up,normalized,low,scratch,input);
        CHECK(cudaStreamSynchronize(stream));
    }

    void challenge(int mode) {
        vector<float> v(packed,0.125f);
        for (int i=0;i<batch;++i) {
            if (mode==1) v[i*n+n-1]=float(i);
            if (mode==2) v[i*n]=float(i%17);
            if (mode==3) v[i*n]=float(i);
            if (mode==4 && i%2) v[i*n+n-1]=-0.f;
            if (mode==4 && !(i%2)) v[i*n+n-1]=0.f;
        }
        // The graph runs on a nonblocking stream. A default-stream H2D
        // from pageable memory can return after staging, before device completion.
        CHECK(cudaMemcpyAsync(input,v.data(),packed*4,cudaMemcpyHostToDevice,stream));
        CHECK(cudaStreamSynchronize(stream));
    }

    void fence(C p) {
        unsigned f[guard];
        CHECK(cudaMemcpy(f,p,guard*4,cudaMemcpyDeviceToHost));
        for (auto x:f) require(x==~0u,"projection fence");
    }

    void measure(int seed,int task,int chunk,int distinct,bool profile=false) {
        constexpr int orders[6][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
        int order=(seed+chunk+6)%6;
        float times[3]={};
        int counts[3]={batch,0,0};
        for (int pos=0;pos<3;++pos) {
            int arm=orders[order][pos];
            CHECK(cudaMemsetAsync(out[arm],255,(outputs+guard)*4,stream));
            if (profile) CHECK(cudaProfilerStart());
            CHECK(cudaEventRecord(start,stream));
            CHECK(cudaGraphLaunch(graphs[arm],stream));
            CHECK(cudaEventRecord(end,stream));
            CHECK(cudaEventSynchronize(end));
            if (profile) CHECK(cudaProfilerStop());
            CHECK(cudaEventElapsedTime(times+arm,start,end));
            if (arm) {
                Plan plan;
                CHECK(cudaMemcpy(&plan,scratch+packed+outputs,sizeof(plan),cudaMemcpyDeviceToHost));
                require(plan.count>=1 && plan.count<=batch,"count");
                counts[arm]=plan.count;
                for (int i=0;i<batch;++i) {
                    int p=plan.parent[i], slot=plan.slot[i];
                    if (p<0 || p>i || plan.parent[p]!=p || slot<0 || slot>=plan.count || plan.compact[slot]!=p)
                        throw std::runtime_error("row mapping");
                }
            }
            fence(scratch+scratchSize);
            fence(out[arm]+outputs);
        }
        if (counts[1]!=counts[2]) throw std::runtime_error("inconsistent maps at chunk "+std::to_string(chunk)+": "+std::to_string(counts[1])+" vs "+std::to_string(counts[2]));
        if (task<0) require(counts[1]==distinct,"adversarial mapping");
        for (int j=1;j<=2;++j)
            compare<<<outputs/256,256,0,stream>>>(out[0],out[j],bad);
        CHECK(cudaStreamSynchronize(stream));
        int mismatch;
        CHECK(cudaMemcpy(&mismatch,bad,4,cudaMemcpyDeviceToHost));
        require(!mismatch,"first projection differs");
        size_t free,total;
        CHECK(cudaMemGetInfo(&free,&total));
        require(free>=640*MiB,"projection headroom");
        for (int pos=0;pos<3;++pos) {
            int arm=orders[order][pos];
            printf("%d,%d,%d,%d,%d,%d,%d,%d,%zu,%.3f,%.6f\n",seed,task,chunk,distinct,pos,arm,
                   counts[arm],outputs,free,setup[arm],times[arm]*1000);
        }
    }
};
}

int main(int argc,char **argv) try {
    using namespace first_rows;
    require(argc==2 || (argc==3 && string(argv[2])=="profile"),"first_rows seed [profile]");
    int seed=std::stoi(argv[1]);
    require(seed>=3 && seed<=1000000,"seed");
    bool profile=argc==3;
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    Trial trial(model);
    puts("seed,task,chunk,unique,position,arm,kept,exact,free_bytes,setup_us,projection_us");
    constexpr int expected[]={1,256,17,256,129};
    for (int i=0;i<5;++i) {
        trial.challenge(i);
        trial.measure(seed,-1,i,expected[i]);
    }
    std::ifstream file("results/v191-inputs.bin",std::ios::binary);
    for (int task=0;task<2;++task) {
        vector<int> ids(task==0?150000:192574);
        file.read(reinterpret_cast<char *>(ids.data()),ids.size()*4);
        require(file.good(),"missing private inputs");
        int chunks=int(ids.size()/batch);
        vector<int> last(248320,-1);
        for (int j=0;j<chunks;++j) {
            if (profile && j!=chunks/2) continue;
            int c=seed%2?j:chunks-1-j;
            auto x=ids.data()+batch*c;
            trial.prepare(model,x,c*batch);
            int unique=0;
            for (int i=0;i<batch;++i) {
                if (last[x[i]]!=j) ++unique;
                last[x[i]]=j;
            }
            trial.measure(seed,task,c,unique,profile);
        }
    }
    require(file.peek()==EOF,"unexpected input size");
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
