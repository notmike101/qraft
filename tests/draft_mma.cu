#include "../src/dflash.cuh"
namespace proposal {
#include "../src/draft_mma.cuh"
}
using namespace proposal;

// Small integer BF16 inputs make every partial sum exact even for K=10240.
// This checks fragment layout, seven-column bounds and warp reductions.
int main(int argc, char **argv) try {
    const bool engine = argc==2 && std::string(argv[1])=="--engine-shapes";
    require(argc==1 || engine,"usage: draft_mma [--engine-shapes]");
    if (engine) {
        size_t free,total;
        CHECK(cudaMemGetInfo(&free,&total));
        require(free>=23000*MiB,"GPU busy");
    }
    Arena a;
    constexpr int Max=65536*2048;
    a.alloc(640*MiB);
    bf *weight=a.get<bf>(Max), *input=a.get<bf>(8*10240);
    uint4 *packed=a.get<uint4>(Max/8);
    float *y=a.get<float>(8*65536);
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    cublasHandle_t h;
    require(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS,"create");
    require(cublasSetStream(h,s)==CUBLAS_STATUS_SUCCESS,"stream");
    std::mt19937 gen(799);
    vector<bf> values(1<<20);
    for(auto &value:values) value=__float2bfloat16(float(int(gen()%19)-9));
    for(int i=0;i<Max;i+=int(values.size()))
        CHECK(cudaMemcpy(weight+i,values.data(),values.size()*2,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(input,values.data()+953,8*10240*2,cudaMemcpyHostToDevice));
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin)); CHECK(cudaEventCreate(&end));
    // The optional pass launches the five actual tile shapes exactly once
    // each for Nsight Compute. Keep the original timing sweep as the default.
    vector<vector<int>> shapes = {{6144,2048,8},{2048,6144,8},{2048,2048,8},{512,2048,8}};
    if (engine) {
        shapes.push_back({26624,2048,7});
        puts("rows,cols,batch,arm,exact");
    } else
        shapes.insert(shapes.end(),{{256,2048,8},{65536,2048,7},{2048,10240,8}});
    for(auto shape:shapes) {
        int rows=shape[0],cols=shape[1],b=shape[2],n=rows*b;
        packDraftTiles<<<rows*cols/2048,256,0,s>>>(weight,packed,cols);
        vector<float> ref(n+1),test(n+1);
        float one=1,zero=0;
        constexpr int Arms=13;
        cudaGraphExec_t graphs[Arms]={};
        const int live = b==7 ? 3 : rows==6144 ? 11 : cols==6144 || rows==512 ? 10 : 12;
        for(int arm=0;arm<Arms;arm++) {
            if (engine && arm && arm!=live) continue;
            auto call=[&] {
                if(!arm) {
                    require(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,rows,b,cols,&one,
                        weight,CUDA_R_16BF,cols,input,CUDA_R_16BF,cols,&zero,y,CUDA_R_32F,rows,
                        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)==CUBLAS_STATUS_SUCCESS,"gemm");
                    return;
                }
#define LAUNCH(W,U,B) draftTile<W,U,B><<<rows/16,32*W,0,s>>>(packed,input,y,rows,cols)
#define ARM(I,W,U) case I: if(b==8) LAUNCH(W,U,8); else LAUNCH(W,U,7); break
                switch(arm) {
                    ARM(1,1,4); ARM(2,1,8); ARM(3,2,4); ARM(4,2,8);
                    ARM(5,4,4); ARM(6,4,8); ARM(7,8,4); ARM(8,8,8);
                    ARM(9,16,4); ARM(10,16,8); ARM(11,4,16); ARM(12,8,16);
                }
#undef ARM
#undef LAUNCH
            };
            CHECK(cudaMemsetAsync(y,0x40,(n+1)*4,s));
            call();
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(test.data(),y,(n+1)*4,cudaMemcpyDeviceToHost));
            if(!arm) ref=test;
            else require(test==ref,"fragment mismatch");
            if (engine) {
                if (arm) printf("%d,%d,%d,%d,%d\n",rows,cols,b,arm,n);
                continue;
            }
            cudaGraph_t graph;
            CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            for(int rep=0;rep<16;rep++) call();
            CHECK(cudaStreamEndCapture(s,&graph));
            CHECK(cudaGraphInstantiate(&graphs[arm],graph,0));
            CHECK(cudaGraphDestroy(graph));
            CHECK(cudaGraphLaunch(graphs[arm],s));
            CHECK(cudaStreamSynchronize(s));
        }
        if (engine) continue;
        for(int pass=0;pass<8;pass++) for(int j=0;j<Arms;j++) {
            int arm=(pass&1)?Arms-1-j:j;
            CHECK(cudaEventRecord(begin,s));
            for(int loop=0;loop<4;loop++) CHECK(cudaGraphLaunch(graphs[arm],s));
            CHECK(cudaEventRecord(end,s)); CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            printf("%d,%d,%d,%d,%d,%.5f\n",rows,cols,b,arm,pass,ms*1000/64);
        }
        for(auto exec:graphs) CHECK(cudaGraphExecDestroy(exec));
    }
    CHECK(cudaEventDestroy(begin)); CHECK(cudaEventDestroy(end));
    cublasDestroy(h);
    CHECK(cudaStreamDestroy(s));
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
