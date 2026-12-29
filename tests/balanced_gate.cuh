#pragma once
#include <nvml.h>

namespace stage_quads {
using namespace quad_routes;
struct Clocks {
    nvmlDevice_t device;
    Clocks() {
        int id;
        char pci[32];
        CHECK(cudaGetDevice(&id));
        CHECK(cudaDeviceGetPCIBusId(pci,sizeof(pci),id));
        require(nvmlInit_v2()==NVML_SUCCESS &&
                nvmlDeviceGetHandleByPciBusId_v2(pci,&device)==NVML_SUCCESS,"NVML initialization");
    }
    ~Clocks() { nvmlShutdown(); }
    unsigned sm() const {
        unsigned mhz;
        require(nvmlDeviceGetClockInfo(device,NVML_CLOCK_SM,&mhz)==NVML_SUCCESS && mhz,"SM clock");
        return mhz;
    }
};

// Williams design. Each arm has every ordinal position once and every
// ordered pair occurs exactly once inside a pass per four-pass square.
constexpr int sequence[4][4] = {{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
inline int choose(int pass, int slot, int seed) {
    int offset = (pass+seed)%4;
    return sequence[seed%2 ? 3-offset : offset][slot];
}

// Each warp hints a different four-route vector for the same CTA.
// Look four 32-column steps ahead without crossing the current panel.
struct Lookahead {
    const float4 *base;
    __device__ __forceinline__ void advance(int k, int j) {
        int next = k*8+j+4;
        int warp = threadIdx.x/32, lane = threadIdx.x%32;
        if (next<64)
            asm volatile("prefetch.global.L1 [%0];" :: "l"(base+warp*2048+next*32+lane));
    }
    __device__ __forceinline__ float4 read(int k, int j, int i, int lane) const {
        return base[i*2048+k*256+j*32+lane];
    }
};

template<int T, bool Hint>
__global__ void __launch_bounds__(256,1)
directGate(const G *g, const Schedule *s, B w, B up, C x, F y) {
    int idx = index<32>(s);
    if (idx<0) return;
    if constexpr (Hint) {
        Lookahead panel{reinterpret_cast<const float4 *>(x)+2*idx*2048};
        routedProduct<T,4,T==Q5K,32,true,true,256,1,false,true,true,true>(
            g,w,panel,y,blockIdx.x,up,nullptr,idx);
    } else {
        routedProduct<T,4,T==Q5K,32,true,true,256,1,false,true,true,true>(
            g,w,x,y,blockIdx.x,up,nullptr,idx);
    }
}
}
