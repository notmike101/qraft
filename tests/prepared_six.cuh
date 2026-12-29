#pragma once

// Optimistic replay only. Prepare all 256 experts before timing either layout.
// Production would need to select a small subset and include conversion costs.
namespace prepared_six {
using namespace eight_window;
#ifndef HOT_SIX
inline uint4 *plain, *biased;

// One warp per original 256-weight block. The product of two signed
// integers (six and eight bits) lies in [-4064,4096]. Keep d separate.
__global__ void prepare(B weights, uint4 *out, uint4 *offset) {
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    int block = index/32, lane = index%32, i = block%32;
    B src = weights + (block/32)*6720;
    unsigned q = reinterpret_cast<const unsigned *>(src)[i*32+lane];
    unsigned hi = reinterpret_cast<const unsigned short *>(src+4096)[i*32+lane];
    uint2 s = reinterpret_cast<const uint2 *>(src+6144)[2*i+lane/16];
    unsigned pair[4] = {};
#pragma unroll
    for (int j=0;j<8;j++) {
        int product = int(sixValue<2>(q,hi,s,j));
        pair[j/2] |= (unsigned(product)&65535u) << (16*(j%2));
    }
    out[index] = make_uint4(pair[0],pair[1],pair[2],pair[3]);
    constexpr unsigned sign = 0x80008000u;
    offset[index] = make_uint4(pair[0]^sign,pair[1]^sign,pair[2]^sign,pair[3]^sign);
}

inline void init(Arena &workspace, B weights) {
    constexpr int words = 256*2048*2*32;
    workspace.alloc(2*size_t(words)*sizeof(uint4));
    plain = workspace.get<uint4>(words);
    biased = workspace.get<uint4>(words);
    prepare<<<words/256,256>>>(weights,plain,biased);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
}

#endif

template<bool Offset>
__global__ void __launch_bounds__(128,3)
project16(const G *g, const Pairs *s, B w, const uint4 *__restrict__ product, C x, F y) {
    if (blockIdx.y>=s->pairs) return;
    unsigned index = s->pair[blockIdx.y];
#ifdef HOT_SIX
    int plane = index>>16;
    index &= 65535;
#endif
    if (index>=g->used) return;
    Tile tile = g->list[index];
    int left = g->count[tile.expert]-tile.offset;
    if (tile.offset%16 || left<13) return;
    tile.size = min(left,16);
    int row = blockIdx.x*16 + threadIdx.x/32*4, lane = threadIdx.x%32;
    B scales = w+(tile.expert*128+row/16)*6720+208*32;
    float acc[4][16] = {};
#pragma unroll
    for (int k=0;k<2;k++) {
        uint4 packed[4];
        float d[4];
#pragma unroll
        for (int r=0;r<4;r++) {
            int block = ((tile.expert*2048+row+r)*2+k);
#ifdef HOT_SIX
            packed[r] = product[(plane*4096+(row+r)*2+k)*32+lane];
#else
            packed[r] = product[block*32+lane];
#endif
            d[r] = hf(scales+2*(block%32));
        }
#pragma unroll
        for (int j=0;j<8;j++) {
            float a[4];
#pragma unroll
            for (int r=0;r<4;r++) {
                uint4 v = packed[r];
                unsigned pair = j<2 ? v.x : j<4 ? v.y : j<6 ? v.z : v.w;
                unsigned bits = pair >> (16*(j%2));
                if constexpr (Offset)
                    a[r] = __uint_as_float(0x4b000000u | (bits&65535u))-8421376.f;
                else
                    a[r] = float(static_cast<short>(bits));
            }
#pragma unroll
            for (int p=0;p<4;p++) {
                float4 v = reinterpret_cast<const float4 *>(x)[(2*index+p)*512+k*256+32*j+lane];
#pragma unroll
                for (int r=0;r<4;r++) {
                    acc[r][4*p]   += v.x*d[r]*a[r];
                    acc[r][4*p+1] += v.y*d[r]*a[r];
                    acc[r][4*p+2] += v.z*d[r]*a[r];
                    acc[r][4*p+3] += v.w*d[r]*a[r];
                }
            }
        }
    }
#pragma unroll
    for (int base=0;base<16;base+=8) {
        float partial[32];
#pragma unroll
        for (int i=0;i<32;i++) partial[i] = acc[i%4][base+i/4];
        float z = reduceScatter<16>(partial,lane);
        int i = base+lane/4;
        if (i<tile.size) {
            int id = g->rows[tile.expert][tile.offset+i];
            y[id*2048+row+lane%4] = z;
        }
    }
}

#ifndef HOT_SIX
inline void apply(int arm, const G *g, const Schedule *s, B w, C x, F y) {
    if (arm==2)
        project16<false><<<dim3(128,Pairs::maxPair),128>>>(g,&s->base,w,plain,x,y);
    else
        project16<true><<<dim3(128,Pairs::maxPair),128>>>(g,&s->base,w,biased,x,y);
    project<Q6K,4,8,4><<<dim3(128,256),128>>>(g,&s->base,w,x,y);
    C tail = x + (G::longRows-LongDownRows)*512*4;
    matrixExpert<Q6K,8,false,4,true,1,true,false,3,512,5,true>
        <<<dim3(64,256),128>>>(g,w,tail,y,512,2048,420,true);
}
#endif
}
