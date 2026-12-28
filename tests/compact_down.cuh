#pragma once
#include "../src/compact_down.cuh"

namespace compact_down {
template<int D>
void run(int arm, const List *g, const Schedule *idx, B w, C input, F out) {
    switch (arm) {
        case 0: return launchActivatedDown<D>(nullptr,g,w,input,out,1536);
        case 1: return apply<D>(nullptr,g,idx,w,input,out);
        case 2: return apply<D,4,4>(nullptr,g,idx,w,input,out);
        case 3: return apply<D,2,4>(nullptr,g,idx,w,input,out);
    }
    require(false,"unknown down layout");
}
}
