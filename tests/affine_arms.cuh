#pragma once
#include "../src/affine_gate.cuh"

// Control uses the same 5-8 and 1-4 route kernels as v61. Hold one
// list unchanged in the last four variants to isolate each contribution.
template<int T>
void compareAffine(const Groups *groups, B w, C x, F y, int b, int arm) {
    constexpr int format = T==Q4K ? 1 : 2, stride = T==Q4K ? 1152 : 1408;
    if (arm == 0 || arm >= 15) {
        if constexpr (T==Q4K)
            routedTile<T,8,2,false><<<dim3(16,b+96),128>>>(groups,w,x,y);
        else
            matrixExpert<T,4,true,8,true,1,false,false,format,2048,2>
                <<<dim3(32,b+96),128>>>(groups,w,x,y,2048,512,stride,false);
    } else {
#define WIDE(I,R,L,BITS,U) case I: affineGate<T,R,false,L,BITS,U><<<dim3(128/R,b+96),128>>>(groups,w,x,y); break
        switch (arm) {
            WIDE(1,4,3,false,1);
            WIDE(2,4,3,true,1);
            WIDE(3,4,5,false,1);
            WIDE(4,4,5,true,1);
            WIDE(5,8,2,false,1);
            WIDE(6,8,2,true,1);
            WIDE(7,8,3,false,1);
            WIDE(8,8,3,true,1);
            WIDE(9,8,4,false,1);
            WIDE(10,8,4,true,1);
            WIDE(11,8,3,false,2);
            WIDE(12,8,3,true,2);
            WIDE(13,8,3,false,1);
            WIDE(14,8,3,true,1);
        }
#undef WIDE
    }
    if (arm==0 || arm==13 || arm==14)
        matrixExpert<T,8,true,4,true,1,true,false,format,2048,2>
            <<<dim3(16,256),128>>>(groups,w,x,y,2048,512,stride,false);
    else if (arm%2)
        affineGate<T,8,true,4,false><<<dim3(16,256),128>>>(groups,w,x,y);
    else
        affineGate<T,8,true,4,true><<<dim3(16,256),128>>>(groups,w,x,y);
}
