#pragma once
// Compare coefficient sharing on paired routes separately from the two
// shorter paths. Include both products and all staging in each measurement.
constexpr int warpArms = 10;

template<int T> void compareWarp(int arm, Groups *g, B gate, B up, C x, F panel, F y, F z) {
    stageGateWindow(nullptr,g,x,panel,T==Q5K || arm==9);
    auto one = [&](B w, F out) {
        if (!arm)
            return projectGateRows<T>(nullptr,g,w,x,panel,out,512);
        const dim3 pairs(32,608), singles(16,608), tails(16,256);
        switch (arm) {
#define COEFF(ID, BLOCKS, BIAS, UNROLL) \
        case ID: routedTile<T,4,BLOCKS,BIAS,16,true,true,128,UNROLL,true> \
                     <<<pairs,128>>>(g,w,panel,out); break
            COEFF(1,3,false,1);
            COEFF(2,3,true,1);
            COEFF(3,3,false,2);
            COEFF(4,3,true,2);
            COEFF(5,4,true,1);
            COEFF(6,2,true,2);
#undef COEFF
            default:
                if constexpr (T == Q4K)
                    routedTile<T,4,3,false,16,true,true,128,2><<<pairs,128>>>(g,w,panel,out);
                else
                    routedTile<T,4,3,true,16,true,true><<<pairs,128>>>(g,w,panel,out);
        }
        if (arm == 7)
            routedTile<T,8,3,true,8,true,true,128,1,true><<<singles,128>>>(g,w,panel,out);
        else if (arm == 8)
            routedTile<T,4,4,true,8,true,true,128,1,true><<<pairs,128>>>(g,w,panel,out);
        else if constexpr (T == Q4K)
            routedTile<T,8,2,false,8,true,true><<<singles,128>>>(g,w,panel,out);
        else
            routedTile<T,4,4,false,8,true,true><<<pairs,128>>>(g,w,panel,out);

        C tail = panel + WindowTailOffset;
        if (arm == 9)
            routedTile<T,8,4,true,4,true,false,128,1,true><<<tails,128>>>(g,w,tail,out);
        else if constexpr (T == Q4K)
            matrixExpert<T,8,true,4,true,1,true,false,1,2048,2>
                <<<tails,128>>>(g,w,x,out,2048,512,1152,false);
        else
            routedTile<T,8,4,false,4,true><<<tails,128>>>(g,w,tail,out);
    };
    one(gate,y);
    one(up,z);
}
