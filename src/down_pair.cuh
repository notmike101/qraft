#pragma once
#include "grouped.cuh"

template<int T, int Rows, int Width, int Blocks, int Threads, int Mode>
__global__ void __launch_bounds__(Threads,Blocks)
downPair(const Groups *g, B w, C scratch, F out) {
    static_assert(T == Q5K || T == Q6K);
    expertProduct<T,Rows,T==Q5K,Width,true,1,false,false,T==Q5K?2:3,512,Mode,true,true,Threads>(
        g,w,scratch,out,512,2048,T==Q5K?352:420,true);
}

template<int T, int Rows, int Blocks, int Threads, int Mode, int SingleRows>
inline void projectPair(cudaStream_t s, const Groups *g, B w, C gate, C up, F x, F y, int batch) {
    constexpr int pack = T == Q5K ? 2 : 3, stride = T == Q5K ? 352 : 420, decode = T == Q5K ? 2 : 5;
    // Two consecutive long tiles already occupy four consecutive float4 rows.
    // The FMA order, the 1-4 row tail list and the activation kernel are unchanged.
    activateDown<true><<<dim3(2,LongDownRows+256),256,0,s>>>(g,gate,up,reinterpret_cast<float4 *>(x));
    downPair<T,Rows,16,Blocks,Threads,Mode>
        <<<dim3(2048/(Rows*(Threads/32)),batch+96),Threads,0,s>>>(g,w,x,y);
    downPair<T,SingleRows,8,2,128,decode><<<dim3(512/SingleRows,batch+96),128,0,s>>>(g,w,x,y);
    matrixExpert<T,8,T==Q5K,4,true,1,true,false,pack,512,decode,true>
        <<<dim3(64,256),128,0,s>>>(g,w,x,y,512,2048,stride,true);
}
