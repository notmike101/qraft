#pragma once
#include "../src/zipped_prompt.cuh"

// Include the input layout conversion in every candidate, even when
// the shared expert might be able to reuse it for a second projection.
template<int N, int Pitch>
inline void residualProbe(int arm, const Tensor &t, C x, F y, F panel, int m, int batch) {
    constexpr int stripe = N == 8192 ? 1 : 4, u = N == 256 ? 2 : 4;
    if (!arm) {
        if constexpr (N==4096 || (N==2048 && Pitch==2048)) {
            if (m>=2048)
                return zipProjection<N,4,4,16,4,3,4>(nullptr,t.gpu,x,y,panel,m,batch);
        }
        return linear(nullptr,t,x,y,batch,nullptr,false,Pitch);
    }
#define TEST(I,R,T,U,L,S,H,D) case I: \
        zipProjection<N,4,R,T,U,L,S,false,Pitch,H,D>(nullptr,t.gpu,x,y,panel,m,batch); break
    switch (arm) {
        // Rows per warp, positions, loop unroll, minimum blocks, stripe, threads, code conversion.
        TEST(1,4,16,u,3,stripe,128,false);
        TEST(2,4,16,u,3,stripe,128,true);
        TEST(3,4,16,2,4,stripe,128,false);
        TEST(4,4,16,2,4,stripe,128,true);
        TEST(5,4,16,u,6,stripe,64,false);
        TEST(6,4,16,u,6,stripe,64,true);
        TEST(7,4,8,2,5,stripe,128,false);
        TEST(8,4,8,2,5,stripe,128,true);
        TEST(9,4,8,u,8,stripe,64,false);
        TEST(10,4,8,u,8,stripe,64,true);
        TEST(11,2,16,2,5,stripe,128,false);
        TEST(12,2,16,u,8,stripe,64,false);
        TEST(13,4,16,u,3,1,128,false);
        TEST(14,4,16,u,3,8,128,false);
        TEST(15,4,8,2,5,1,128,false);
        TEST(16,4,8,2,5,8,128,false);
        TEST(17,4,16,u,5,2,64,false);
        TEST(18,4,16,u,7,stripe,64,false);
        TEST(19,4,16,2,2,stripe,256,false);
        TEST(20,4,16,u,2,2,128,false);
    }
#undef TEST
}
