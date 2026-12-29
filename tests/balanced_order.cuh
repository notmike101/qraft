#pragma once
#include <nvml.h>

namespace balanced_order {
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
}
