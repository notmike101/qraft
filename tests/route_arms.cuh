#pragma once
#include "../src/route_pair.cuh"

constexpr int PairArms = 30;

// Every timing includes staging and both the gate and up projections. Short
// tiles remain on the original implementation unless explicitly selected.
template<int T>
inline void pairTrial(int arm, Groups *groups, B gate, B up, C x, F temp, F y, F z, int b) {
    constexpr int format = T == Q4K ? 1 : 2, stride = T == Q4K ? 1152 : 1408;
    bool stageLong = (arm >= 1 && arm <= 8) || (arm >= 13 && arm <= 20) || arm >= 25;
    bool stageShort = (arm >= 9 && arm <= 12) || arm >= 25;
    if (stageLong && stageShort)
        stageGateRows<true,true>(nullptr,groups,x,temp);
    else if (stageLong)
        stageGateRows<true,false>(nullptr,groups,x,temp);
    else if (stageShort)
        stageGateRows<false,true>(nullptr,groups,x,temp);
    for (int i = 0; i < 2; ++i) {
        B w = i ? up : gate;
        F out = i ? z : y;
#define RUN(R,L,D,W,Z,P,H,U) routedTile<T,R,L,D,W,Z,P,H,U> \
        <<<dim3(512/(R*(H/32)),W==4 ? 256 : b+96),H>>>(groups,w,Z ? temp : x,out)
        switch (arm) {
            case 1: RUN(4,3,false,8,true,false,128,1); break;
            case 2: RUN(4,4,false,8,true,false,128,1); break;
            case 3: RUN(4,4,true,8,true,false,128,1); break;
            case 4: RUN(8,2,false,8,true,false,128,1); break;
            case 5: RUN(8,3,false,8,true,false,128,1); break;
            case 6: RUN(8,3,true,8,true,false,128,1); break;
            case 7: RUN(4,3,false,8,true,false,128,2); break;
            case 8: RUN(8,5,false,8,true,false,64,1); break;
            case 13: case 14: case 15: case 16: case 17: case 18: case 19: case 20:
            case 25: case 26: case 27: case 28: case 29:
                if (arm==13)
                    RUN(4,2,false,16,true,true,128,1);
                else if (arm==14 || arm==25)
                    RUN(4,3,false,16,true,true,128,1);
                else if (arm==15 || arm==26)
                    RUN(4,3,true,16,true,true,128,1);
                else if (arm==16 || arm==27)
                    RUN(4,5,false,16,true,true,64,1);
                else if (arm==17)
                    RUN(4,3,false,16,true,true,128,2);
                else if (arm==18)
                    RUN(2,4,false,16,true,true,128,1);
                else if (arm==19 || arm==28)
                    RUN(4,2,true,16,true,true,128,1);
                else
                    RUN(4,6,false,16,true,true,64,1);
                if constexpr (T==Q4K)
                    RUN(8,2,false,8,true,true,128,1);
                else
                    RUN(4,4,false,8,true,true,128,1);
                break;
            case 21: case 22: case 23: case 24:
                if (arm==21)
                    RUN(4,2,false,16,false,true,128,1);
                else if (arm==22)
                    RUN(4,3,false,16,false,true,128,1);
                else if (arm==23)
                    RUN(4,3,true,16,false,true,128,1);
                else
                    RUN(4,5,false,16,false,true,64,1);
                if constexpr (T==Q4K)
                    RUN(8,2,false,8,false,true,128,1);
                else
                    RUN(4,4,false,8,false,true,128,1);
                break;
            default:
                if constexpr (T==Q4K)
                    RUN(8,2,false,8,false,false,128,1);
                else
                    matrixExpert<T,4,true,8,true,1,false,false,format,2048,2>
                        <<<dim3(32,b+96),128>>>(groups,w,x,out,2048,512,stride,false);
        }
        if (!stageShort)
            matrixExpert<T,8,true,4,true,1,true,false,format,2048,2>
                <<<dim3(16,256),128>>>(groups,w,x,out,2048,512,stride,false);
        else if (arm==9)
            RUN(8,3,false,4,true,false,128,1);
        else if (arm==11)
            RUN(8,4,true,4,true,false,128,1);
        else if (arm==12)
            RUN(8,5,false,4,true,false,64,1);
        else
            RUN(8,4,false,4,true,false,128,1);
#undef RUN
    }
}
