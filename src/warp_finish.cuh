#pragma once
// Reduce N independent FP32 sums using the same XOR tree as warpSum.
// After consuming a bit, lanes with that bit set keep the upper half of
// the outputs. The final result for output i is in lane i*(32/N).
template<int N,int D=16>
__device__ __forceinline__ float finishTile(float *z,int lane) {
    static_assert(N>0 && N<=2*D && !(N&(N-1)));
    if constexpr(N>1) {
#pragma unroll
        for(int i=0;i<N/2;i++) {
            float a=z[i],b=z[i+N/2];
            float peer=__shfl_xor_sync(0xffffffff,lane&D?a:b,D);
            z[i]=(lane&D?b:a)+peer;
        }
        if constexpr(D==1) return z[0];
        else return finishTile<N/2,D/2>(z,lane);
    } else {
        float x=z[0];
#pragma unroll
        for(int bit=D;bit;bit/=2) x+=__shfl_xor_sync(0xffffffff,x,bit);
        return x;
    }
}
