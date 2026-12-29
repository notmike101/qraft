#pragma once

namespace step_gate {
using namespace quad_routes;

// Reuse the 32-route panel and its original reduction. Change only how
// many successive groups of 32 K columns the compiler sees at once.
template<int T, int Steps, int Blocks>
__global__ void __launch_bounds__(128,Blocks)
shortLoop(const G *g, const Schedule *s, B gate, B up, C input, F y) {
    static_assert((Steps == 2 || Steps == 4) && (T == Q4K || T == Q5K));
    constexpr int bytes = T == Q4K ? 144 : 176;
    constexpr int bits = T == Q4K ? 4 : 5;
    int tile = index<32>(s);
    if (tile < 0) return;
    int lane = threadIdx.x % 32, row = 2*(4*blockIdx.x + threadIdx.x/32);
    int expert = g->list[tile].expert;
    const float4 *x = reinterpret_cast<const float4 *>(input) + 2*tile*2048 + lane;
    float sums[32][4] = {};
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        uint4 header[4];
        unsigned low[4], high[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            B bank = r < 2 ? gate : up;
            B p = bank + ((expert*512 + row + r%2)*8 + k)*bytes;
            header[r] = *reinterpret_cast<const uint4 *>(p);
            low[r] = reinterpret_cast<const unsigned *>(p + (T == Q4K ? 16 : 48))[lane];
            high[r] = T == Q4K ? 0 : p[16+lane];
        }
#pragma unroll 1
        for (int base = 0; base < 8; base += Steps) {
            unsigned code[4], scale[4], offset[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint4 h = header[r];
                // The six-bit fields in the second half use high bits from
                // the first half. Select a word before the static byte extracts.
                unsigned a = base < 4 ? h.y & 0x3f3f3f3fu :
                    (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u);
                unsigned b = base < 4 ? h.z & 0x3f3f3f3fu :
                    ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u);
                scale[r] = a >> (8*(base%4));
                offset[r] = b >> (8*(base%4));
                // In Q5_K the seventh code crosses the word boundary.
                // base*bits is at most 30, so the funnel shift never wraps.
                code[r] = __funnelshift_r(low[r],high[r],base*bits);
            }
#pragma unroll
            for (int j = 0; j < Steps; ++j) {
                float w[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float d = __half2float(__ushort_as_half(header[r].x & 65535));
                    float dm = __half2float(__ushort_as_half(header[r].x >> 16));
                    unsigned c = (code[r] >> (bits*j)) & ((1u << bits)-1);
                    unsigned sc = __byte_perm(scale[r],0u,0x4440u+j);
                    float v = __uint_as_float(0x4b000000u + sc*c) - 8388608.f;
                    float mn = T == Q5K ?
                        __uint_as_float(__byte_perm(offset[r],0x4b000000u,0x7650u+j)) - 8388608.f :
                        float(__byte_perm(offset[r],0u,0x4440u+j));
                    w[r] = d*v - dm*mn;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 v = x[i*2048 + k*256 + (base+j)*32];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        sums[4*i][r] += v.x*w[r];
                        sums[4*i+1][r] += v.y*w[r];
                        sums[4*i+2][r] += v.z*w[r];
                        sums[4*i+3][r] += v.w*w[r];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float gates[32], values[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int i = 16*h + (j/8)*4 + j%4, col = j/4%2;
            gates[j] = sums[i][col];
            values[j] = sums[i][2+col];
        }
        float a = reduceScatter<16>(gates,lane);
        float b = reduceScatter<16>(values,lane);
        int group = 2*tile + 4*h + lane/8, col = row + lane/4%2;
        y[(group*512+col)*4+lane%4] = silu(a)*b;
    }
}

template<int T>
void apply(int arm, const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    if (!arm) return quad_routes::apply<T>(nullptr,g,s,w,up,x,panel,y);
    dim3 grid(64,maxQuad);
    if (arm == 1) shortLoop<T,4,2><<<grid,128>>>(g,s,w,up,panel,y);
    if (arm == 2) shortLoop<T,2,2><<<grid,128>>>(g,s,w,up,panel,y);
    if (arm == 3) shortLoop<T,2,3><<<grid,128>>>(g,s,w,up,panel,y);
    gateGrid<T,4,16,3,T==Q4K?2:1><<<dim3(64,256),128>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(nullptr,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128>>>(g,&s->base,w,up,panel,y);
}
}
