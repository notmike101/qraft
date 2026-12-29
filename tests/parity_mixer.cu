// Change the internal panel permutation only. Check in v147 layout on the host.
#define MIXER_PARITY_PANEL
#include "mixer_probe.cuh"
#include "parity_mixer.cuh"

namespace packed_norm {
bool packedInput(int) { return true; }
bool writesGate(int) { return false; }

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    if (!arm)
        return applyFolded(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.y);
    auto packed = reinterpret_cast<float4 *>(a.plain);
    auto panel = reinterpret_cast<float4 *>(a.panel);
    normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
    dim3 down(1,b/8,17), up(width/4,b/16);
    if (arm==1) {
        signedDown<<<down,128>>>(w.down,packed,a.low,a.panel);
        signedUp<<<up,128>>>(w.up,panel,a.plain,a.y);
    } else {
        parityDown<<<down,128>>>(w.down,packed,a.low,a.panel);
        if (arm==2) parityUp<false><<<up,128>>>(w.up,panel,a.plain,a.y);
        else parityUp<true><<<up,128>>>(w.up,panel,a.plain,a.y);
    }
}
}
