#pragma once

// Eight-chunk down projection. Each warp consumes two consecutive Q6_K
// blocks per output channel. Their fp16 multipliers share one aligned word.
namespace six_pair {
using G = eight_window::G;
using Pairs = eight_window::Pairs;
static_assert(G::capacity==2048 && Pairs::maxPair==1072);
static_assert(256ull*128*32*210 < (1ull<<31));

template<int Unroll>
__global__ void __launch_bounds__(128,3)
product(const G *g, const Pairs *s, B weights, C input, F out) {
    if (blockIdx.y>=s->pairs) return;
    unsigned id = s->pair[blockIdx.y];
    if (id>=g->used) return;
    Tile t = g->list[id];
    int remaining = g->count[t.expert]-t.offset;
    if (t.offset%16 || remaining<13) return;
    int count = min(16,remaining);
    int lane = threadIdx.x%32, warp = threadIdx.x/32;
    int row = blockIdx.x*16 + warp*4;
    // One block owns 16 output channels. The offset of each warp in
    // the three packed planes is invariant across the two dot halves.
    B tile = weights + (t.expert*128 + blockIdx.x)*(32*210);
    const auto q = reinterpret_cast<const unsigned *>(tile) + warp*256 + lane;
    const auto hi = reinterpret_cast<const unsigned short *>(tile + 32*128) + warp*256 + lane;
    const auto sc = reinterpret_cast<const uint2 *>(tile + 32*192) + warp*16 + lane/16;
    const auto deltas = reinterpret_cast<const unsigned *>(tile + 32*208) + warp*4;
    const auto x = reinterpret_cast<const float4 *>(input) + id*1024 + lane;
    unsigned halves[4];
#pragma unroll
    for (int r=0;r<4;r++) halves[r] = deltas[r];
    float sums[4][16] = {};
#pragma unroll Unroll
    for (int k=0;k<2;k++) {
        unsigned codes[4],top[4];
        uint2 scales[4];
        float d[4];
#pragma unroll
        for (int r=0;r<4;r++) {
            int b = 2*r+k;
            codes[r] = q[32*b];
            top[r] = hi[32*b];
            scales[r] = __ldg(sc + 2*b);
            d[r] = __half2float(__ushort_as_half((halves[r]>>(16*k))&65535));
        }
#pragma unroll
        for (int j=0;j<8;j++) {
            float a[4];
#pragma unroll
            for (int r=0;r<4;r++) a[r] = sixValue<2>(codes[r],top[r],scales[r],j);
#pragma unroll
            for (int p=0;p<4;p++) {
                float4 v = x[512*p + 256*k + 32*j];
#pragma unroll
                for (int r=0;r<4;r++) {
                    sums[r][4*p]   += v.x*d[r]*a[r];
                    sums[r][4*p+1] += v.y*d[r]*a[r];
                    sums[r][4*p+2] += v.z*d[r]*a[r];
                    sums[r][4*p+3] += v.w*d[r]*a[r];
                }
            }
        }
    }
#pragma unroll
    for (int b=0;b<16;b+=8) {
        float vals[32];
#pragma unroll
        for (int i=0;i<32;i++) vals[i] = sums[i%4][b+i/4];
        float z = reduceScatter<16>(vals,lane);
        int i = b + lane/4;
        if (i<count) out[g->rows[t.expert][t.offset+i]*2048 + row + lane%4] = z;
    }
}

template<int U>
void apply(const G *g,const Pairs *s,B w,C input,F out,cudaStream_t stream=nullptr) {
    product<U><<<dim3(128,Pairs::maxPair),128,0,stream>>>(g,s,w,input,out);
    eight_window::project<Q6K,4,8,4><<<dim3(128,256),128,0,stream>>>(g,s,w,input,out);
    C tail = input + (G::longRows-LongDownRows)*512*4;
    matrixExpert<Q6K,8,false,4,true,1,true,false,3,512,5,true>
        <<<dim3(64,256),128,0,stream>>>(g,w,tail,out,512,2048,420,true);
}
}
