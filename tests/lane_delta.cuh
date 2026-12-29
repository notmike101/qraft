#pragma once
#include "../src/lane_delta.cuh"

namespace lane_delta {
template<int W,bool Shared,bool Major,int U,typename Step>
void launch(cudaStream_t s,const Step &v) {
    producer<W,Shared,Major><<<dim3(64,256),128,0,s>>>(v.raw,v.before,v.history,v.w,v.A,v.bias,v.tmp,v.ba);
    reader<W,Major,U><<<256,128,0,s>>>(v.tmp,v.ba,v.state,v.output,256);
}

// Independent host-side inverse, also checking the untouched scratch region.
inline void unpack(int arm,const vector<unsigned> &src,vector<unsigned> &dst) {
    int width=arm==1 ? 2 : (arm%4==0 ? 1 : 4);
    bool major=arm==5;
    for (int t=0;t<256;t++) {
        for (int h=0;h<32;h++)
            for (int lane=0;lane<16;lane++)
                for (int part=0;part<8;part++) {
                    int i=(part/width*16+lane)*width+part%width;
                    int base=major ? (h*256+t)*128 : t*12288+h*128;
                    dst[t*12288+h*128+part*16+lane]=src[base+i];
                }
        int value=major ? (256+t)*4096 : t*12288+4096;
        memcpy(dst.data()+t*12288+4096,src.data()+value,4096*4);
        int fence=major ? (512+t)*4096 : t*12288+8192;
        for (int j=0;j<4096;j++) require(src[fence+j]==~0u,"scratch gate overwritten");
    }
}
}
