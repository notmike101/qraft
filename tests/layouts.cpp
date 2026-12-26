// Compare three compiled versions of the same prompt layout. No model needed.
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

void check(CUresult code) {
    if (code != CUDA_SUCCESS) {
        const char *message = nullptr;
        cuGetErrorString(code,&message);
        throw std::runtime_error(message ? message : "driver failure");
    }
}

int main(int argc, char **argv) try {
    if (argc!=5)
        throw std::runtime_error("usage: layouts cxx17.cubin cxx20.cubin zip4.cubin mangledZipName");
    check(cuInit(0));
    CUdevice device;
    CUcontext context;
    check(cuDeviceGet(&device,0));
    check(cuDevicePrimaryCtxRetain(&context,device));
    check(cuCtxSetCurrent(context));
    CUstream stream;
    check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    CUevent start,stop;
    check(cuEventCreate(&start,CU_EVENT_DEFAULT));
    check(cuEventCreate(&stop,CU_EVENT_DEFAULT));
    CUmodule modules[3];
    CUfunction fn[3];
    for (int a=0; a<3; ++a) {
        check(cuModuleLoad(&modules[a],argv[a+1]));
        check(cuModuleGetFunction(&fn[a],modules[a],a==2?"zip4":argv[4]));
    }
    constexpr int features=2048, copies=16, repeats=128, guard=64;
    size_t words = features*256*copies+guard;
    CUdeviceptr src,dst;
    check(cuMemAlloc(&src,words*4));
    check(cuMemAlloc(&dst,words*4));
    std::vector<unsigned> input(words), result(words), expected(words,0xffffffffu);
    std::mt19937 rng(64);
    for (auto &v: input) v=rng();
    check(cuMemcpyHtoD(src,input.data(),words*4));
    puts("batch,pass,arm,exact,us");
    for (int batch: {240,256}) {
        int step=features*batch;
        for (int i=0;i<copies*step;++i) {
            int j=i%(features*4);
            expected[i-j+(j%features)*4+j/features]=input[i];
        }
        CUgraphExec executable[3];
        for (int a=0;a<3;++a) {
            CUgraph graph;
            check(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
            for (int i=0;i<repeats;++i) {
                auto x=src+4ull*(i%copies)*step, y=dst+4ull*(i%copies)*step;
                void *args[]={&x,&y};
                check(cuLaunchKernel(fn[a],8,batch/4,1,256,1,1,0,stream,args,nullptr));
            }
            check(cuStreamEndCapture(stream,&graph));
            check(cuGraphInstantiate(&executable[a],graph,0));
            check(cuGraphDestroy(graph));
            check(cuMemsetD32Async(dst,0xffffffffu,words,stream));
            check(cuGraphLaunch(executable[a],stream));
            check(cuStreamSynchronize(stream));
            check(cuMemcpyDtoH(result.data(),dst,words*4));
            if (result!=expected) throw std::runtime_error("layout mismatch");
        }
        for (int p=-6;p<30;++p) {
            for (int i=0;i<3;++i) {
                int a=((p+6)/2+(p%2?2-i:i))%3;
                check(cuEventRecord(start,stream));
                check(cuGraphLaunch(executable[a],stream));
                check(cuEventRecord(stop,stream));
                check(cuEventSynchronize(stop));
                float ms;
                check(cuEventElapsedTime(&ms,start,stop));
                if (p>=0) printf("%d,%d,%d,%d,%.6f\n",batch,p,a,copies*step,ms*1000/repeats);
            }
        }
        for (auto exec: executable) check(cuGraphExecDestroy(exec));
    }
    check(cuMemFree(dst));
    check(cuMemFree(src));
    for (auto module: modules) check(cuModuleUnload(module));
    check(cuEventDestroy(stop));
    check(cuEventDestroy(start));
    check(cuStreamDestroy(stream));
    check(cuDevicePrimaryCtxRelease(device));
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
