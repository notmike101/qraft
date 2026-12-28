#pragma once

// Reuse the gate's pair and single lists while their activated float4s
// are still consecutive. The separate one-to-four route tail is unchanged.
namespace compact_down {
using List = fusion_window::Six;
using Schedule = fusion_window::PanelSchedule<List>;

template<int D, int Rows, int Width, int Blocks>
__global__ void __launch_bounds__(128,Blocks)
project(const List *g, const Schedule *schedule, B w, C input, F out) {
    int i = blockIdx.y;
    if (i >= (Width==16 ? schedule->pairs : schedule->singles))
        return;
    unsigned tile = Width==16 ? schedule->pair[i] : schedule->single[i];
    constexpr bool five = D==Q5K;
    expertProduct<D,Rows,five,Width,true,1,false,false,five?2:3,512,five?2:5,true,true,128,List,true>(
        g,w,input,out,512,2048,five?352:420,true,tile);
}

template<int D>
void run(int arm, const List *g, const Schedule *idx, B w, C input, F out) {
    static_assert(D==Q5K || D==Q6K);
    if (!arm)
        return launchActivatedDown<D>(nullptr,g,w,input,out,1536);
    constexpr bool five = D==Q5K;
    constexpr int rows = five ? 8 : 4;
    switch (arm) {
        case 1: project<D,4,16,3><<<dim3(128,Schedule::maxPair),128>>>(g,idx,w,input,out); break;
        case 2: project<D,4,16,4><<<dim3(128,Schedule::maxPair),128>>>(g,idx,w,input,out); break;
        case 3: project<D,2,16,4><<<dim3(256,Schedule::maxPair),128>>>(g,idx,w,input,out); break;
        default: require(false,"unknown down layout");
    }
    project<D,rows,8,five?3:4><<<dim3(512/rows,Schedule::maxSingle),128>>>(g,idx,w,input,out);
    C tail = input + (List::longRows-LongDownRows)*512*4;
    matrixExpert<D,8,five,4,true,1,true,false,five?2:3,512,five?2:5,true>
        <<<dim3(64,256),128>>>(g,w,tail,out,512,2048,five?352:420,true);
}
}
