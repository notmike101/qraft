// Probe the complete prompt residual mixer, including both Q8 products.
// The v85 control and all alternatives use the same weights and lane order.
#include "mixer_probe.cuh"

namespace packed_norm {
bool packedInput(int arm) { return arm>=2; }
bool writesGate(int) { return true; }

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    if (arm==3)
        return apply(nullptr,b,a.x,w.norm,w.down,w.up,a.plain,a.low,a.panel,a.gate,a.y);
    bool single = arm==2;
    auto packed = reinterpret_cast<float4 *>(single ? a.plain : a.panel);
    if (arm==0) {
        norm<<<4*b,256>>>(a.x,w.norm,a.plain,width,branches);
        zipProjection<8192,4,4,8,2,5,1>(nullptr,w.down,a.plain,a.low,a.panel,260,b);
    } else {
        if (single)
            normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
        else
            normalize<true><<<b,256>>>(a.x,w.norm,packed,a.plain);
        zippedPrompt<8192,4,4,8,2,5,false><<<dim3(1,b/8,17),128>>>(w.down,packed,a.low,260);
    }
    activate<<<b,256>>>(a.low,260);
    zipProjection<256,4,4,16,2,4,4,false,260>(nullptr,w.up,a.low,a.gate,a.panel,8192,b);
    if (single)
        combine<<<dim3(8,b/4),256>>>(packed,a.gate,a.y);
    else
        mix<<<dim3(8,b),256>>>(a.plain,a.gate,a.y);
}
}
