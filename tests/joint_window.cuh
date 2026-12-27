#pragma once
// Compare sharing a grid, a block neighbourhood or individual warps.
// Each lane reduces the same K sequence and writes the original rank.
namespace joint_window {
constexpr int arms = 7;

template<int T, int Rows, int Width, int Blocks, bool Bias, int Unroll, int Mode>
__global__ void __launch_bounds__(128,Blocks)
pairedProjection(const FourGroups *g, B gate, B up, C panel, F y, F z) {
    [[maybe_unused]] constexpr int blocks = 512/(4*Rows);
    if constexpr (Mode==3) {
        routedProduct<T,Rows,Bias,Width,true,true,128,Unroll,false,true>(
            g,gate,panel,y,blockIdx.x,up,z);
    } else {
        bool other = Mode==1 ? blockIdx.x>=blocks : (blockIdx.x & 1);
        int column = Mode==1 ? blockIdx.x%blocks : blockIdx.x/2;
        routedProduct<T,Rows,Bias,Width,true,true,128,Unroll,false,false>(
            g,other ? up : gate,panel,other ? z : y,column);
    }
}

template<int T, int Mode, int Short>
void dispatch(FourGroups *g, B gate, B up, C x, C panel, F y, F z) {
    const dim3 grid(64,FourGroups::longRows/2);
    pairedProjection<T,4,16,3,T==Q5K,T==Q4K ? 2 : 1,Mode><<<grid,128>>>(g,gate,up,panel,y,z);
    constexpr int rows = T==Q4K ? 8 : 4;
    [[maybe_unused]] const dim3 smaller(256/rows,FourGroups::longRows/2);
    if constexpr (Short==4) {
        // The small-tile coefficient probe from v69, now at 1,024.
        const dim3 single(16,FourGroups::longRows/2);
        routedTile<T,8,3,true,8,true,true,128,1,true><<<single,128>>>(g,gate,panel,y);
        routedTile<T,8,3,true,8,true,true,128,1,true><<<single,128>>>(g,up,panel,z);
    } else
        pairedProjection<T,rows,8,T==Q4K ? 2 : 4,false,1,Short><<<smaller,128>>>(g,gate,up,panel,y,z);

    auto tail = [&](B w, F out) {
        if constexpr (T==Q4K)
            matrixExpert<T,8,true,4,true,1,true,false,1,2048,2>
                <<<dim3(16,256),128>>>(g,w,x,out,2048,512,1152,false);
        else
            routedTile<T,8,4,false,4,true><<<dim3(16,256),128>>>(
                g,w,panel+(FourGroups::longRows-LongDownRows)*2048*4,out);
    };
    tail(gate,y);
    tail(up,z);
}

template<int T>
void run(int arm, FourGroups *g, B gate, B up, C x, F panel, F y, F z) {
    stageGateWindow(nullptr,g,x,panel,T==Q5K);
    switch (arm) {
#define JOINT(ID,L,S) case ID: dispatch<T,L,S>(g,gate,up,x,panel,y,z); break
        JOINT(1,1,1);
        JOINT(2,2,2);
        JOINT(3,3,3);
        JOINT(4,3,2);
        JOINT(5,2,4);
        JOINT(6,3,4);
#undef JOINT
    }
}
}
