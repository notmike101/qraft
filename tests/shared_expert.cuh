#pragma once
#include "shared_cpu.h"
#include "../src/host_workers.h"
#include <atomic>

// Test offloading a suffix of the shared Q8 gate/up projections while all
// eight routed experts run. This uses no extra model or device scratch slots.
namespace shared_cpu {
#ifdef SHARED_GRAPH
struct Graphs {
    cudaGraphExec_t exec[4][2] = {};
    ~Graphs() {
        for (auto &pair : exec)
            for (auto g : pair)
                if (g) cudaGraphExecDestroy(g);
    }
};
#endif
struct Probe {
    static constexpr int batch=1536, maxRows=192, cols=512, width=2048;
    static constexpr int matrix=batch*cols;
    static constexpr int ranked=batch*16384;
    static_assert(ranked+2*matrix==fusion_window::Six::longRows*width*4);
    static constexpr int rows[] = {0,0,96,192};
    struct Job { Probe *owner; int count; } jobs[4];
    HostWorkers pool;
    vector<Row> weights;
    vector<float> reference,observed;
    B gate,up;
    float *input=nullptr, *output=nullptr;
    cudaStream_t side;
    cudaEvent_t ready,retired,returned;
    std::atomic<bool> failed{false};

    Probe(Weights &model,Arena &arena,int layer,int threads)
        : pool(threads),weights(2*cols),reference(4*matrix),observed(2*matrix) {
        auto raw = arena.get<Byte>(2*MiB);
        auto load = [&](int idx,const string &name) {
            auto t = model.a.tensors.at("blk."+std::to_string(layer)+".ffn_"+name+"_shexp.weight");
            require(t.type==Q8 && t.rows==cols && t.cols==width && t.bytes==size_t(cols)*width/32*34,
                    "shared weight layout");
            for (int j=0;j<cols;++j) {
                auto &r = weights[idx*cols+j];
                for (int k=0;k<64;++k) {
                    auto p = t.host+34*(64*j+k);
                    half scale;
                    memcpy(&scale,p,2);
                    r.scale[k] = __half2float(scale);
                    memcpy(r.code+32*k,p+2,32);
                }
            }
            auto dst = arena.get<Byte>(t.bytes);
            CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
            packQ8<<<width*cols/1024,256>>>(raw,dst,width*cols/128);
            return dst;
        };
        gate=load(0,"gate");
        up=load(1,"up");
        CHECK(cudaMallocHost(&input,maxRows*width*sizeof(float)));
        CHECK(cudaMallocHost(&output,maxRows*2*cols*sizeof(float)));
        CHECK(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
        for (auto event : {&ready,&retired,&returned})
            CHECK(cudaEventCreateWithFlags(event,cudaEventDisableTiming));
        for (int i=0;i<4;++i) jobs[i]={this,rows[i]};
        CHECK(cudaDeviceSynchronize());
    }
    ~Probe() {
        cudaStreamSynchronize(side);
        cudaStreamDestroy(side);
        for (auto event : {ready,retired,returned}) cudaEventDestroy(event);
        cudaFreeHost(input);
        cudaFreeHost(output);
    }
    static void CUDART_CB compute(void *data) {
        auto &job = *static_cast<Job *>(data);
        auto &a = *job.owner;
        try {
            a.pool.run(2*cols,[&](size_t first,size_t end) {
                project(a.weights.data(),a.input,a.output,job.count,int(first),int(end));
            });
        } catch (...) {
            a.failed.store(true);
        }
    }
#ifdef SHARED_GRAPH
    void verify(int arm,int window,F base) {
        F dst=base+ranked;
        F dstUp=arm ? dst+matrix : dst+2*matrix+batch*width;
        CHECK(cudaMemcpy(observed.data(),dst,matrix*4,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(observed.data()+matrix,dstUp,matrix*4,cudaMemcpyDeviceToHost));
        require(!failed.load() && !memcmp(reference.data()+window*2*matrix,observed.data(),2*matrix*4),
                "captured shared mismatch");
    }
#endif
    void begin(int arm,C x) {
        int n=rows[arm];
        if (!n) return;
        CHECK(cudaEventRecord(ready));
        CHECK(cudaStreamWaitEvent(side,ready));
        CHECK(cudaMemcpyAsync(input,x+(batch-n)*width,n*width*4,cudaMemcpyDeviceToHost,side));
        CHECK(cudaLaunchHostFunc(side,compute,jobs+arm));
    }
    void release(int arm,F base,bool checking) {
        // The routed gate no longer reads the staged 102 MiB input. The
        // downstream scatter uses only the first 96 MiB of that space.
        if (checking && arm)
            CHECK(cudaMemsetAsync(base+ranked,255,2*matrix*4));
        int n=rows[arm];
        if (!n) return;
        CHECK(cudaEventRecord(retired));
        CHECK(cudaStreamWaitEvent(side,retired));
        for (int j=0;j<2;++j)
            CHECK(cudaMemcpyAsync(base+ranked+(j+1)*matrix-n*cols,output+j*n*cols,
                                  n*cols*4,cudaMemcpyHostToDevice,side));
        CHECK(cudaEventRecord(returned,side));
    }
    void finish(int arm,C x,F base,F scratch,int window,bool checking) {
        int n=rows[arm], b=batch-n;
        F dst=base+ranked;
        F dstUp=arm ? dst+matrix : scratch+batch*width;
        auto panel=reinterpret_cast<float4 *>(scratch);
        zipPositions<4,width><<<dim3(8,b/4),256>>>(x,panel);
        dim3 grid(8,b/16,4);
        zippedPrompt<2048,4,4,16,4,3,false><<<grid,128>>>(gate,panel,dst,cols);
        zippedPrompt<2048,4,4,16,4,3,false><<<grid,128>>>(up,panel,dstUp,cols);
        if (n) CHECK(cudaStreamWaitEvent(nullptr,returned));
        if (checking) {
            F ref=reference.data()+window*2*matrix;
            F host=arm ? observed.data() : ref;
            CHECK(cudaMemcpy(host,dst,matrix*4,cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(host+matrix,dstUp,matrix*4,cudaMemcpyDeviceToHost));
            require(!failed.load(),"CPU shared worker failed");
            if (!arm) {
                for (int i=0;i<2*matrix;++i)
                    if (!std::isfinite(ref[i])) throw std::runtime_error("missing shared output");
            } else {
                require(!memcmp(ref,host,2*matrix*4),"shared projection mismatch");
            }
        }
    }
};
}
