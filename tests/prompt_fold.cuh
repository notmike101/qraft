#pragma once
#include "../src/folded_prompt.cuh"

namespace prompt_fold {
template<int N, int Pitch, int Stripe>
inline void dispatch(int arm, B w, C x, F y, F scratch, int m, int b) {
    constexpr int T = N==8192 ? 8 : 16;
    constexpr int U = N==256 || N==8192 ? 2 : 4;
    constexpr int blocks = N==256 ? 4 : N==8192 ? 5 : 3;
    constexpr bool bias = N==512;
    switch (arm) {
        case 0: return zipProjection<N,4,4,T,U,blocks,Stripe,false,Pitch,128,bias>(nullptr,w,x,y,scratch,m,b);
        case 1: return project<N,Pitch,T,U,blocks,Stripe,bias,1>(nullptr,w,x,y,scratch,m,b);
        case 2: return project<N,Pitch,T,U,blocks,Stripe,bias,2>(nullptr,w,x,y,scratch,m,b);
        case 3: return project<N,Pitch,T,U,blocks,Stripe,bias,3>(nullptr,w,x,y,scratch,m,b);
        case 4: return project<N,Pitch,16,U,3,Stripe,bias,4>(nullptr,w,x,y,scratch,m,b);
        case 5: return project<N,Pitch,16,2,4,Stripe,bias,3>(nullptr,w,x,y,scratch,m,b);
        case 6: return project<N,Pitch,8,1,5,Stripe,bias,3>(nullptr,w,x,y,scratch,m,b);
    }
    require(false,"unknown fold");
}

template<int N, int Pitch>
inline void run(int arm, B w, C x, F y, F scratch, int m, int b) {
    if constexpr (N==2048)
        if (m==512)
            return dispatch<N,Pitch,8>(arm,w,x,y,scratch,m,b);
    return dispatch<N,Pitch,N==8192 ? 1 : 4>(arm,w,x,y,scratch,m,b);
}
}
