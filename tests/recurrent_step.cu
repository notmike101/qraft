// Replay the full recurrent step after the two input projections.
// All timed arms include preparation, the state transition and output gating.
#include "replay_products.cuh"
#include "balanced_order.cuh"
#ifdef QRAFT_LANE_DELTA
#include "lane_delta.cuh"
#ifdef QRAFT_EIGHT_DELTA
#include "delta_eight.cuh"
#endif
#else
#include "prompt_taps.cuh"
#endif

namespace {
constexpr int batch=256, guard=64, reps=8, nx=batch*12288, nb=batch*64;
constexpr int nh=3*8192, ns=4096*128, ny=batch*4096;

struct Step {
    F raw, ba, history, state, output, tmp, before;
    C w, A, bias, norm;

    void run(cudaStream_t s,int arm) {
#ifdef QRAFT_LANE_DELTA
        CHECK(cudaMemcpyAsync(before,history,nh*4,cudaMemcpyDeviceToDevice,s));
#ifdef QRAFT_EIGHT_DELTA
        if (arm==0) {
            prepareJournal<<<dim3(64,batch),128,0,s>>>(raw,ba,before,history,w,A,bias,tmp,ba);
            recurrent::deltaGroup<16,2,4><<<256,128,0,s>>>(tmp,ba,state,output,batch);
        } else {
            lane_delta::producer<4,false,false><<<dim3(64,batch),128,0,s>>>(raw,before,history,w,A,bias,tmp,ba);
            switch (arm) {
                case 1:
                case 4: lane_delta::reader<4,false,8><<<512,64,0,s>>>(tmp,ba,state,output,batch); break;
                case 2: delta_eight::step<1,8><<<512,64,0,s>>>(tmp,ba,state,output,batch); break;
                case 3: delta_eight::step<2,8><<<256,64,0,s>>>(tmp,ba,state,output,batch); break;
                case 5: delta_eight::step<1,4><<<512,64,0,s>>>(tmp,ba,state,output,batch); break;
                case 6: delta_eight::step<1,2><<<512,64,0,s>>>(tmp,ba,state,output,batch); break;
                case 7: delta_eight::step<1,1><<<512,64,0,s>>>(tmp,ba,state,output,batch); break;
            }
        }
#elif defined(QRAFT_BLOCK_DELTA)
        // Only the grid changes within each four-arm group. Both readers
        // own two rows per half warp and have no inter-warp communication.
        constexpr int sizes[4]={128,32,64,256};
        const int threads=sizes[arm%4], blocks=32768/threads;
        if (arm<4) {
            prepareJournal<<<dim3(64,batch),128,0,s>>>(raw,ba,before,history,w,A,bias,tmp,ba);
            recurrent::deltaGroup<16,2,4><<<blocks,threads,0,s>>>(tmp,ba,state,output,batch);
        } else {
            lane_delta::producer<4,false,false><<<dim3(64,batch),128,0,s>>>(raw,before,history,w,A,bias,tmp,ba);
            lane_delta::reader<4,false,8><<<blocks,threads,0,s>>>(tmp,ba,state,output,batch);
        }
#else
        switch (arm) {
            case 0:
            case 4:
                prepareJournal<<<dim3(64,batch),128,0,s>>>(raw,ba,before,history,w,A,bias,tmp,ba);
                recurrent::deltaGroup<16,2,4><<<256,128,0,s>>>(tmp,ba,state,output,batch);
                break;
#ifdef QRAFT_UNROLL_DELTA
            case 1:
            case 2:
                prepareJournal<<<dim3(64,batch),128,0,s>>>(raw,ba,before,history,w,A,bias,tmp,ba);
                if (arm==1)
                    recurrent::deltaGroup<16,2,8><<<256,128,0,s>>>(tmp,ba,state,output,batch);
                else
                    recurrent::deltaGroup<16,2,16><<<256,128,0,s>>>(tmp,ba,state,output,batch);
                break;
            case 3: lane_delta::launch<4,true,false,8>(s,*this); break;
            case 5: lane_delta::launch<4,false,false,8>(s,*this); break;
            case 6: lane_delta::launch<4,true,false,16>(s,*this); break;
            case 7: lane_delta::launch<4,true,false,32>(s,*this); break;
#else
            case 1: lane_delta::launch<2,false,false,4>(s,*this); break;
            case 2: lane_delta::launch<4,false,false,4>(s,*this); break;
            case 3: lane_delta::launch<4,true,false,4>(s,*this); break;
            case 5: lane_delta::launch<4,true,true,4>(s,*this); break;
            case 6: lane_delta::launch<4,true,false,2>(s,*this); break;
            case 7: lane_delta::launch<4,true,false,8>(s,*this); break;
#endif
        }
#endif
#else
        F x=raw;
        if (arm<5) {
            if (arm==0 || arm==4)
                convolution<1><<<32,256,0,s>>>(raw,raw,history,w,batch);
            if (arm==1) taps::channels<128><<<64,128,0,s>>>(raw,history,w,batch);
            if (arm==2) taps::channels<64><<<128,64,0,s>>>(raw,history,w,batch);
            if (arm==3) taps::channels<32><<<256,32,0,s>>>(raw,history,w,batch);
            prepare<<<dim3(32,batch),128,0,s>>>(raw,ba,A,bias);
        } else {
            x=tmp;
            CHECK(cudaMemcpyAsync(before,history,nh*4,cudaMemcpyDeviceToDevice,s));
            if (arm==5)
                prepareJournal<<<dim3(64,batch),128,0,s>>>(raw,ba,before,history,w,A,bias,x,ba);
            if (arm==6)
                taps::strip<1><<<dim3(64,batch),128,0,s>>>(raw,before,history,w,A,bias,x,ba);
            if (arm==7)
                taps::strip<4><<<dim3(64,batch/4),128,0,s>>>(raw,before,history,w,A,bias,x,ba);
        }
        recurrent::deltaGroup<16,2,4><<<256,128,0,s>>>(x,ba,state,output,batch);
#endif
        gated<false><<<32*batch,128,0,s>>>(output,raw,norm);
    }
};

struct Trial {
    Step steps[reps];
    cudaGraphExec_t graph[8]{};
    cudaStream_t stream;
    F raw, ba, initial;
    int token,layer;
    ~Trial() {
        for (auto g:graph) if (g) cudaGraphExecDestroy(g);
    }
    void load(Weights &model,Arena &a,cudaStream_t s,replay::Product &product) {
        stream=s;
        token=product.token;
        layer=product.layer;
        product.load(a);
        require(product.ref.size()==nx,"wrong raw input");
        auto weight = [&](string name,int n) {
            auto &t=model.a.tensors.at("blk."+std::to_string(layer)+"."+name);
            require(t.type==F32 && t.bytes==n*4,"wrong weight type or size");
            auto dst=a.get<float>(n);
            CHECK(cudaMemcpy(dst,t.host,t.bytes,cudaMemcpyHostToDevice));
            return dst;
        };
        auto &beta=model.a.tensors.at("blk."+std::to_string(layer)+".ssm_beta_alpha.weight");
        require(beta.type==Q8 && beta.cols==2048 && beta.rows==64 && beta.bytes==2048*64/32*34,"bad beta");
        auto codes=a.get<Byte>(beta.bytes),packed=a.get<Byte>(beta.bytes);
        CHECK(cudaMemcpy(codes,beta.host,beta.bytes,cudaMemcpyHostToDevice));
        ba=a.get<float>(nb);
        packQ8<<<128,256>>>(codes,packed,2048*64/128);
        zippedPrompt<2048,4,4,16,4,3,false><<<dim3(4,16,1),128>>>(packed,product.x,ba,64);
        raw=product.y;
        CHECK(cudaMemcpy(raw,product.ref.data(),nx*4,cudaMemcpyHostToDevice));
        initial=a.get<float>(nh+ns);
        vector<float> init(nh+ns);
        for (int i=0;i<nh+ns;i++) init[i]=float((i*41)%127-63)/1024.f;
        CHECK(cudaMemcpy(initial,init.data(),init.size()*4,cudaMemcpyHostToDevice));
        auto buf=[&](int n) {
            F ptr=a.get<float>(n+guard);
            CHECK(cudaMemset(ptr,255,(n+guard)*4));
            return ptr;
        };
        Step step{nullptr,nullptr,buf(nh),buf(ns),buf(ny),buf(nx),buf(nh),
                  weight("ssm_conv1d.weight",32768),weight("ssm_a",32),
                  weight("ssm_dt.bias",32),weight("ssm_norm.weight",128)};
        for (auto &r:steps) {
            r=step;
            r.raw=buf(nx);
            r.ba=buf(nb);
        }
        CHECK(cudaDeviceSynchronize());
    }
    void reset(int n) {
        for (int i=0;i<n;i++) {
            CHECK(cudaMemcpyAsync(steps[i].raw,raw,nx*4,cudaMemcpyDeviceToDevice,stream));
            CHECK(cudaMemcpyAsync(steps[i].ba,ba,nb*4,cudaMemcpyDeviceToDevice,stream));
        }
        CHECK(cudaMemcpyAsync(steps->history,initial,nh*4,cudaMemcpyDeviceToDevice,stream));
        CHECK(cudaMemcpyAsync(steps->state,initial+nh,ns*4,cudaMemcpyDeviceToDevice,stream));
    }
    static vector<unsigned> fetch(C ptr,int n) {
        vector<unsigned> data(n+guard);
        CHECK(cudaMemcpy(data.data(),ptr,data.size()*4,cudaMemcpyDeviceToHost));
        for (int i=n;i<n+guard;i++) require(data[i]==~0u,"overrun");
        data.resize(n);
        return data;
    }
    void check(replay::Product &product) {
        vector<unsigned> ref[2];
        for (int arm=0;arm<8;arm++) {
            reset(2);
            for (int i=0;i<2;i++) {
                auto &r=steps[i];
                CHECK(cudaMemsetAsync(r.output,255,ny*4,stream));
                CHECK(cudaMemsetAsync(r.tmp,255,nx*4,stream));
                r.run(stream,arm);
                CHECK(cudaStreamSynchronize(stream));
                auto x=fetch(r.raw,nx),y=fetch(r.tmp,nx);
                auto scratch=fetch(r.before,nh);
#ifdef QRAFT_LANE_DELTA
                require(!memcmp(x.data(),product.ref.data(),nx*4),"mutated projection");
#ifdef QRAFT_EIGHT_DELTA
                lane_delta::unpack(arm==0 ? 0 : 3,y,x);
#elif defined(QRAFT_BLOCK_DELTA)
                lane_delta::unpack(arm<4 ? 0 : 3,y,x);
#elif defined(QRAFT_UNROLL_DELTA)
                lane_delta::unpack(arm<=2 || arm==4 ? 0 : 3,y,x);
#else
                lane_delta::unpack(arm,y,x);
#endif
#else
                if (arm>=5) {
                    require(!memcmp(x.data(),product.ref.data(),nx*4),"mutated projection");
                    for (int j=0;j<batch;j++) {
                        int off=j*12288;
                        memcpy(x.data()+off,y.data()+off,8192*4);
                        for (int k=8192;k<12288;k++) require(y[off+k]==~0u,"overwritten gate");
                    }
                }
#endif
                for (int j=0;j<batch;j++) {
                    int off=j*12288+8192;
                    require(!memcmp(x.data()+off,product.ref.data()+off,4096*4),"gate input changed");
                }
                auto append=[&](F p,int n) {
                    auto data=fetch(p,n);
                    x.insert(x.end(),data.begin(),data.end());
                };
                append(r.ba,nb);
                append(r.history,nh);
                append(r.state,ns);
                append(r.output,ny);
                if (!arm) {
                    for (unsigned word:x) require((word&0x7f800000u)!=0x7f800000u,"nonfinite reference");
                    ref[i]=x;
                } else if (x!=ref[i]) {
                    fprintf(stderr,"arm=%d chunk=%d first_mismatch=%zu\n",arm,i,
                            size_t(std::mismatch(x.begin(),x.end(),ref[i].begin()).first-x.begin()));
                    require(false,"recurrent state or output changed");
                }
            }
        }
    }
    void capture() {
        for (int arm=0;arm<8;arm++) {
            CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
            for (auto &step:steps) step.run(stream,arm);
            cudaGraph_t g;
            CHECK(cudaStreamEndCapture(stream,&g));
            CHECK(cudaGraphInstantiate(&graph[arm],g,0));
            CHECK(cudaGraphDestroy(g));
        }
    }
};
}

int main(int argc,char **argv) try {
#ifdef QRAFT_EIGHT_DELTA
    require(argc==2,"usage: eight_delta check|profile|217|218");
    string mode=argv[1];
    require(mode=="check" || mode=="profile" || mode=="217" || mode=="218","bad mode");
#elif defined(QRAFT_BLOCK_DELTA)
    require(argc==2,"usage: block_delta check|profile|216|217");
    string mode=argv[1];
    require(mode=="check" || mode=="profile" || mode=="216" || mode=="217","bad mode");
#elif defined(QRAFT_UNROLL_DELTA)
    require(argc==2,"usage: unroll_delta check|profile|107|108");
    string mode=argv[1];
    require(mode=="check" || mode=="profile" || mode=="107" || mode=="108","bad mode");
#elif defined(QRAFT_LANE_DELTA)
    require(argc==2,"usage: lane_delta check|profile|106|107");
    string mode=argv[1];
    require(mode=="check" || mode=="profile" || mode=="106" || mode=="107","bad mode");
#else
    require(argc==2,"usage: recurrent_step check|profile|104|105");
    string mode=argv[1];
    require(mode=="check" || mode=="profile" || mode=="104" || mode=="105","bad mode");
#endif
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"busy GPU");
    Weights model("C:/models/Qwen4-35B-A3B");
    Arena a;
    a.alloc(768*MiB);
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Trial trials[3];
    for (int i=0;i<3;i++) {
        auto &p=replay::cases[3*i];
        trials[i].load(model,a,s,p);
        trials[i].check(p);
        trials[i].capture();
    }
    if (mode=="profile" || mode=="check") {
        if (mode=="profile") {
            CHECK(cudaProfilerStart());
            for (auto &t:trials) for (int arm=0;arm<8;arm++) {
                t.reset(1);
                t.steps[0].run(s,arm);
            }
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaProfilerStop());
        }
        puts("token,layer,exact_words_per_step");
        for (auto &t:trials) printf("%d,%d,%d\n",t.token,t.layer,nx+nb+nh+ns+ny);
    } else {
        int seed=std::stoi(mode);
        balanced_order::Clocks clocks;
        cudaEvent_t start,end;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&end));
        puts("seed,token,layer,pass,group,slot,arm,us,before_mhz,after_mhz");
        for (int p=-1;p<24;p++) for (int i=0;i<3;i++) for (int g=0;g<2;g++) {
            auto &t=trials[seed%2 ? 2-i : i];
            int group=(g+seed+p)%2;
            for (int slot=0;slot<4;slot++) {
                int arm=4*group+balanced_order::choose(p,slot,seed);
                unsigned before=clocks.sm();
                t.reset(reps);
                CHECK(cudaEventRecord(start,s));
                CHECK(cudaGraphLaunch(t.graph[arm],s));
                CHECK(cudaEventRecord(end,s));
                CHECK(cudaEventSynchronize(end));
                unsigned after=clocks.sm();
                float ms;
                CHECK(cudaEventElapsedTime(&ms,start,end));
                if (p>=0) printf("%d,%d,%d,%d,%d,%d,%d,%.6f,%u,%u\n",seed,t.token,t.layer,p,group,slot,
                                arm,ms*1000/reps,before,after);
            }
        }
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(end));
    }
    CHECK(cudaStreamDestroy(s));
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
