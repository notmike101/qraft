// Resource screen only. Never launch a model kernel or allocate model weights.
#include "../src/engine.cuh"
#include "../src/quad_gate.cuh"

namespace {
using namespace quad_routes;

// Keep the production four-row warp and 32 assignments intact. Change only
// the number of warps sharing a block and the compiler's residency target.
template<int T, int Threads, int MinBlocks>
__global__ void __launch_bounds__(Threads,MinBlocks)
smallGate(const G *groups, const Schedule *schedule, B gate, B up, C input, F out) {
    int i = quad_routes::index<32>(schedule);
    if (i<0) return;
    routedProduct<T,4,T==Q5K,32,true,true,Threads,1,false,true,true,true>(
        groups,gate,input,out,blockIdx.x,up,nullptr,i);
}

template<int T, int Threads, int MinBlocks, class Function>
void resources(Function fn) {
    static_assert(256 % (Threads/32)==0);
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr,fn));
    require(attr.binaryVersion==86 && attr.maxThreadsPerBlock==Threads,"unexpected gate shape");
    int blocks=0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,Threads,0));
    require(blocks>0,"no resident blocks");
    printf("%d,%d,%d,%d,%d,%zu,%zu,%d,%d\n",T==Q4K?4:5,Threads,MinBlocks,
           256/(Threads/32),attr.numRegs,attr.localSizeBytes,attr.sharedSizeBytes,
           blocks,blocks*(Threads/32));
}

template<int T>
void screen() {
    // Compare the production bound and two smaller blocks with the
    // same eight-warps-per-SM target against stricter bounds.
    resources<T,128,2>(gateGrid<T,4,32,2,1>);
    resources<T,128,3>(gateGrid<T,4,32,3,1>);
    resources<T,64,4>(smallGate<T,64,4>);
    resources<T,64,5>(smallGate<T,64,5>);
    resources<T,32,8>(smallGate<T,32,8>);
    resources<T,32,9>(smallGate<T,32,9>);
}
}

int main() try {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,0));
    require(prop.major==8 && prop.minor==6 && prop.warpSize==32,"expected SM 86");
    puts("bits,threads,requested_blocks,grid_x,registers,local_bytes,shared_bytes,resident_blocks,resident_warps");
    screen<Q4K>();
    screen<Q5K>();
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
