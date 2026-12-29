// Evaluate GDN and sparse attention input products on recorded target verification rows.
#include "../src/engine.cuh"
#include <cuda_profiler_api.h>

namespace {
constexpr int layers[] = {0,3,18,19,38,39};
constexpr int steps[4][2] = {{104,100},{100,101},{100,102},{100,101}};

#ifdef QRAFT_STREAM_NARROW
using namespace stream_narrow;
#endif

struct Sample {
    int turn, width, layer;
    bool qsa;
    JointInputs p{};
    F x;
    vector<float> gold;

    void load(Arena &a, JointInputs weights, int t, int w, int l) {
        turn=t;
        width=w;
        layer=l;
        qsa = l%4==3;
        int rows = w*(qsa ? 9216 : 12352);
        string path = "results/narrow158b/"+std::to_string(t)+"-"+std::to_string(steps[t][w-1])+
                      "-"+std::to_string(w)+"-"+std::to_string(l)+".bin";
        std::ifstream in(path,std::ios::binary);
        vector<float> input(2048*w);
        gold.resize(rows+32);
        in.read(reinterpret_cast<char *>(input.data()),input.size()*sizeof(float));
        in.read(reinterpret_cast<char *>(gold.data()),rows*sizeof(float));
        require(in.good() && in.peek()==EOF,"missing or malformed narrow sample "+path);
        for (float f:gold) require(std::isfinite(f),"invalid projection");
        memset(gold.data()+rows,255,32*sizeof(float));
        x=a.get<float>(input.size());
        CHECK(cudaMemcpy(x,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
        p=weights;
        p.out=a.get<float>(gold.size());
        p.aux=p.out+w*(qsa?8192:12288);
        p.v=qsa?p.aux+w*512:nullptr;
    }

#ifdef QRAFT_STREAM_NARROW
    template<int Policy>
    void stream() const {
        if (width==1)
            streamGdn<Policy><<<1544,128>>>(p.main,p.side,x,p.out,nullptr,p.aux,nullptr);
        else if (qsa)
            streamPair<Policy,true><<<2304,64>>>(p,reinterpret_cast<const float4 *>(x));
        else
            streamPair<Policy,false><<<1544,128>>>(p,reinterpret_cast<const float4 *>(x));
    }
#endif
    void run(int arm) const {
#ifdef QRAFT_STREAM_NARROW
        if (width!=1 || !qsa) {
            if (arm==1) return stream<1>();
            if (arm==2) return stream<2>();
            if (arm==3) return stream<3>();
        } else arm=0;
#endif
        require(arm==0,"unsupported test");
        if (width==1) {
            if (qsa)
                subwarpInput<true,1,4,2,true,false><<<576,128>>>(p,x);
            else
                narrowInput<1,2,4,true,true><<<1544,128>>>(p.main,p.side,x,p.out,nullptr,p.aux);
        } else if (qsa)
            jointPanel<2,2,2,true,0><<<2304,64>>>(p,reinterpret_cast<const float4 *>(x));
        else
            jointPanel<2,2,2,false,1><<<1544,128>>>(p,reinterpret_cast<const float4 *>(x));
    }
    void verify(int arm) const {
        vector<float> got(gold.size());
        CHECK(cudaMemset(p.out,255,gold.size()*4));
        run(arm);
        CHECK(cudaMemcpy(got.data(),p.out,got.size()*4,cudaMemcpyDeviceToHost));
        require(!memcmp(got.data(),gold.data(),got.size()*4),
                "projection mismatch at "+std::to_string(layer)+" width "+std::to_string(width));
        printf("%d,%d,%d,%d,%d\n",turn,width,layer,arm,int(got.size()-32));
    }
};

#ifdef QRAFT_STREAM_NARROW
// A new layer follows each launch, including the last launch of each strip.
// Four balanced orders put every arm in each position and behind every other arm.
void timeStrips(const vector<Sample> &samples, bool reverse) {
    constexpr int order[4][4] = {{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
    cudaEvent_t start,end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    for (int i=0;i<3;i++) {
        int group=reverse?2-i:i;
        int w=group==0?1:2;
        bool qsa=group==2;
        vector<const Sample *> strip;
        for (int t=0;t<4;t++)
            for (auto &s:samples)
                if (s.turn==t && s.qsa==qsa && s.width==w)
                    strip.push_back(&s);
        require(strip.size()==12,"invalid strip");
        for (int pass=-8;pass<24;pass++) {
            for (int j=0;j<4;j++) {
                int arm=order[(pass+8)%4][reverse?3-j:j];
                CHECK(cudaEventRecord(start));
                for (int k=0;k<32;k++)
                    for (const auto *sample:strip) sample->run(arm);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,start,end));
                if (pass>=0)
                    printf("event,%d,%d,%d,%d,%d,%d,%.7f\n",int(reverse),w,int(qsa),pass,j,arm,ms);
            }
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}
#endif

void probe(int arm) {
    Weights model("C:/models/Qwen4-35B-A3B");
    Arena a;
    a.alloc(192*MiB);
    auto tmp=a.get<Byte>(32*MiB);
    vector<Sample> samples;
    for (int l:layers) {
        bool qsa=l%4==3;
        auto pack=[&](const string &suffix,int rows) {
            auto &w=model.a.tensors.at("blk."+std::to_string(l)+"."+suffix+".weight");
            require(w.type==Q8 && w.cols==2048 && w.rows==rows && w.planes==1 &&
                    w.bytes==rows*2176,"projection dimensions");
            CHECK(cudaMemcpy(tmp,w.host,w.bytes,cudaMemcpyHostToDevice));
            auto dst=a.get<Byte>(w.bytes);
            packQ8<<<rows*2,256>>>(tmp,dst,rows*16);
            return dst;
        };
        JointInputs weights{};
        weights.main=qsa?pack("attn_q",8192):pack("attn_qkv_gate",12288);
        weights.side=qsa?pack("attn_k",512):pack("ssm_beta_alpha",64);
        if (qsa) weights.value=pack("attn_v",512);
        for (int t=0;t<4;t++)
            for (int w=1;w<=2;w++) {
                samples.emplace_back();
                samples.back().load(a,weights,t,w,l);
#ifdef QRAFT_STREAM_NARROW
                for (int id=0;id<4;id++) samples.back().verify(id);
#else
                samples.back().verify(arm);
#endif
            }
    }
#ifdef QRAFT_STREAM_NARROW
    if (arm<0) {
        require(arm==-1 || arm==-2,"unknown order");
        timeStrips(samples,arm==-2);
        return;
    }
#endif
    if (arm>=0) {
        CHECK(cudaProfilerStart());
        for (auto &sample:samples)
            if (sample.turn==0) sample.run(arm);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
    }
}
}

int main(int argc, char **argv) try {
    require(argc==2,"usage: replay_narrow arm");
    probe(std::stoi(argv[1]));
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
