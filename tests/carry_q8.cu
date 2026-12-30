// Four-arm Q8 replay for loop entry, unrolling and shared weight decoding.
// Preserve lane ownership, every multiply and the XOR tree.
#include "replay_products.cuh"

#ifdef QRAFT_TEAM_Q8
#include "team_q8.cuh"
#elif defined(QRAFT_LOCALITY_Q8)
#include "locality_q8.cuh"
#endif

namespace carry {
#ifdef QRAFT_TEAM_Q8
using team_q8::launch;
#elif defined(QRAFT_LOCALITY_Q8)
using local_q8::launch;
#elif defined(QRAFT_LONG_UNROLL)
// Avoid some loop-entry waits by visiting the back edge less often.
// Use precisely the original products, packing, tile, grid and scatter.
template<int Mode>
void launch(const replay::Product &p) {
    constexpr int unroll = Mode == 2 ? 16 : 8;
    constexpr int blocks = Mode == 3 ? 4 : 3;
    dim3 grid(4,16,p.m/64);
    if (p.n == 2048)
        zippedPrompt<2048,4,4,16,unroll,blocks,false><<<grid,128>>>(p.w,p.x,p.y,p.m);
    else
        zippedPrompt<4096,4,4,16,unroll,blocks,false><<<grid,128>>>(p.w,p.x,p.y,p.m);
}
#else
template<int N, int Mode>
__global__ void __launch_bounds__(128,3)
product(B w, const float4 *__restrict__ x, F y, int m) {
    constexpr bool weights = Mode & 1, input = Mode & 2;
    static_assert(N % 512 == 0 && Mode >= 1 && Mode <= 3);
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.z * gridDim.x + blockIdx.x) * 16 + threadIdx.x / 32 * 4;
    const int first = blockIdx.y * 16;
    auto codes = reinterpret_cast<const unsigned *>(w) + row * (N/4) + lane;
    auto scales = reinterpret_cast<const uint2 *>(w + N*m) + row * (N/128);
    auto panel = x + first/4*N + lane;
    float acc[16][4] = {};
    unsigned nextCode = 0;
    uint2 nextScale{};
    float4 nextInput{};
    if constexpr (weights) {
        nextCode = codes[0];
        nextScale = scales[0];
    }
    if constexpr (input) nextInput = panel[0];
#pragma unroll 1
    for (int base = 0; base < N/128; base += 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int k = base + u;
            unsigned q[4];
            uint2 d[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (weights && u == 0 && r == 0) {
                    q[r] = nextCode;
                    d[r] = nextScale;
                } else {
                    q[r] = codes[r*(N/4) + k*32];
                    d[r] = scales[r*(N/128) + k];
                }
            }
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                // No extra fetch at the boundary, including the final tile.
                if (u == 3 && f == 2 && base + 4 < N/128) {
                    if constexpr (weights) {
                        nextCode = codes[(base+4)*32];
                        nextScale = scales[base+4];
                    }
                    if constexpr (input) nextInput = panel[(base+4)*128];
                }
                float v[16];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    auto a = input && u == 0 && f == 0 && t == 0
                                 ? nextInput : panel[t*N + k*128 + f*32];
                    v[t*4] = a.x;
                    v[t*4+1] = a.y;
                    v[t*4+2] = a.z;
                    v[t*4+3] = a.w;
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    unsigned bits = (f < 2 ? d[r].x : d[r].y) >> (16*(f%2));
                    float scale = __half2float(__ushort_as_half(bits & 65535));
                    float code = float((signed char)(q[r] >> (8*f)));
#pragma unroll
                    for (int t = 0; t < 16; ++t)
                        acc[t][r] += v[t] * scale * code;
                }
            }
        }
    }
#pragma unroll
    for (int offset = 0; offset < 64; offset += 32) {
        float v[32];
#pragma unroll
        for (int j = 0; j < 32; ++j)
            v[j] = acc[(offset+j)/4][j%4];
        y[(first+(offset+lane)/4)*m + row + lane%4] = reduceScatter<16>(v,lane);
    }
}

template<int Mode>
void launch(const replay::Product &p) {
    dim3 grid(4,16,p.m/64);
    if (p.n == 2048)
        product<2048,Mode><<<grid,128>>>(p.w,p.x,p.y,p.m);
    else
        product<4096,Mode><<<grid,128>>>(p.w,p.x,p.y,p.m);
}
#endif
void run(const replay::Product &p, int mode) {
    switch (mode) {
    case 0: return p.launch();
    case 1: return launch<1>(p);
    case 2: return launch<2>(p);
    case 3: return launch<3>(p);
    default: throw std::runtime_error("unknown variant");
    }
}
} // namespace carry

int main(int argc, char **argv) try {
    require(argc == 2, "expected forward|reverse|profile|check");
    string cmd = argv[1];
    bool reverse = cmd == "reverse", profile = cmd == "profile";
#ifdef QRAFT_TEAM_Q8
    if (cmd=="tile") {
        size_t free,total;
        CHECK(cudaMemGetInfo(&free,&total));
        require(free >= 23000*MiB,"GPU busy");
        Arena arena;
        arena.alloc(128*MiB);
        auto &a = replay::cases[0], &b = replay::cases[1];
        a.load(arena);
        b.load(arena);
        team_q8::checkTile<2048>(a);
        team_q8::checkTile<4096>(b);
        puts("exact tiles=6 plus fences");
        return 0;
    }
#endif
    require(reverse || profile || cmd == "forward" || cmd == "check", "mode");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free >= 23000*MiB,"GPU busy");
    Arena arena;
    arena.alloc(512*MiB);
    for (auto &p : replay::cases) p.load(arena);
    for (auto &p : replay::cases)
        for (int m=0; m<4; ++m) {
            CHECK(cudaMemset(p.y,255,(p.ref.size()+64)*sizeof(float)));
            carry::run(p,m);
            p.check(false);
        }
    fprintf(stderr,"exact cases=9 arms=4 words=17301504 per arm plus fences\n");
    if (cmd == "check") return 0;
    if (profile) {
        CHECK(cudaProfilerStart());
        for (auto &p : replay::cases)
            for (int m=0; m<4; ++m) carry::run(p,m);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return 0;
    }
    cudaEvent_t start,end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    constexpr int order[4][4] = {{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
    constexpr int reps = 12;
    puts("direction,pass,slot,position,layer,n,m,arm,reps,ms");
    for (int pass=0; pass<24; ++pass)
        for (int j=0; j<9; ++j) {
            auto &p = replay::cases[reverse ? 8-j : j];
            for (int slot=0; slot<4; ++slot) {
                int mode = order[(pass+j)%4][reverse ? 3-slot : slot];
                CHECK(cudaEventRecord(start));
                for (int r=0; r<reps; ++r) carry::run(p,mode);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,start,end));
                printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%.7f\n",cmd.c_str(),pass,slot,p.token,p.layer,p.n,p.m,
                       mode,reps,ms);
            }
        }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
