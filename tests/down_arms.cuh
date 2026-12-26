#pragma once
#include "../src/down_pair.cuh"

constexpr int PairArms = 13;
template<int T>
inline void downTrial(int arm, const Groups *g, B w, C gate, C up, F x, F y, int b) {
    constexpr int mode = T==Q5K ? 2 : 5, rows = T==Q5K ? 8 : 4;
    switch (arm) {
    case 0: launchZippedDown<T>(nullptr,g,w,gate,up,x,y,b); break;
#define PAIR(I,R,L,H,M,S) case I: projectPair<T,R,L,H,M,S>(nullptr,g,w,gate,up,x,y,b); break
        PAIR(1,4,2,128,mode,rows);
        PAIR(2,4,3,128,mode,rows);
        PAIR(3,4,4,128,mode,rows);
        PAIR(4,4,5,64,mode,rows);
        PAIR(5,4,6,64,mode,rows);
        PAIR(6,2,4,128,mode,rows);
        PAIR(7,2,5,128,mode,rows);
        PAIR(8,4,2,128,T==Q5K?1:3,rows);
        PAIR(9,4,3,128,T==Q5K?1:3,rows);
        PAIR(10,4,2,128,mode,rows==4?8:4);
        PAIR(11,4,3,128,mode,rows==4?8:4);
        PAIR(12,4,5,64,mode,rows==4?8:4);
#undef PAIR
    }
}
