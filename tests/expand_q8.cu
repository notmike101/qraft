// A layer reuses its Q8 weights across all chunks in a sweep. Move some
// conversions to that boundary, with no change to the rounded products.
#include "replay_products.cuh"
#include "balanced_order.cuh"

#ifdef QRAFT_ROW_WORDS
#include "row_words.cuh"
#else
namespace expand_q8 {
using replay::Product;

// 1: FP32 scales only, 2: exact half codes only, 3: FP32 scales and codes.
// Original weights stay resident, including for decode. Scratch is per matrix.
template<int Mode>
__global__ void unpack(B weights, int cells, float *scratch) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if constexpr (Mode!=2) {
        if (i<cells/32)
            scratch[i] = __half2float(reinterpret_cast<const half *>(weights+cells)[i]);
    }
    if constexpr (Mode!=1) {
        unsigned q = reinterpret_cast<const unsigned *>(weights)[i];
        if constexpr (Mode==2) {
            __half2 *dst = reinterpret_cast<__half2 *>(scratch)+2*i;
            dst[0] = __floats2half2_rn((signed char)q,(signed char)(q>>8));
            dst[1] = __floats2half2_rn((signed char)(q>>16),(signed char)(q>>24));
        } else {
            reinterpret_cast<float4 *>(scratch+cells/32)[i] =
                make_float4((signed char)q,(signed char)(q>>8),(signed char)(q>>16),(signed char)(q>>24));
        }
    }
}

template<int N,int Mode>
__global__ void __launch_bounds__(128,3) project(B w,const float *__restrict__ tmp,
                                               const float4 *__restrict__ x,F y,int m) {
    constexpr int R=4,T=16;
    using Codes = std::conditional_t<Mode==1,unsigned,std::conditional_t<Mode==2,uint2,float4>>;
    using Scales = std::conditional_t<Mode==2,uint2,float4>;
    const int lane=threadIdx.x%32;
    const int row=(blockIdx.z*gridDim.x+blockIdx.x)*16+threadIdx.x/32*4;
    const int first=blockIdx.y*T;
    const Codes *codes;
    const Scales *scales;
    if constexpr (Mode==1) codes=reinterpret_cast<const Codes *>(w);
    if constexpr (Mode==2) codes=reinterpret_cast<const Codes *>(tmp);
    if constexpr (Mode==3) codes=reinterpret_cast<const Codes *>(tmp+N*m/32);
    if constexpr (Mode==2) scales=reinterpret_cast<const Scales *>(w+N*m);
    else scales=reinterpret_cast<const Scales *>(tmp);
    float acc[T][R]={};
#pragma unroll 4
    for (int k=0;k<N/128;k++) {
        Codes q[R];
        Scales d[R];
#pragma unroll
        for (int r=0;r<R;r++) {
            q[r]=codes[(row+r)*(N/4)+k*32+lane];
            d[r]=scales[(row+r)*(N/128)+k];
        }
#pragma unroll
        for (int f=0;f<4;f++) {
            float v[T];
#pragma unroll
            for (int p=0;p<T/4;p++) {
                float4 a=x[(first/4+p)*N+k*128+32*f+lane];
                v[4*p]=a.x;
                v[4*p+1]=a.y;
                v[4*p+2]=a.z;
                v[4*p+3]=a.w;
            }
#pragma unroll
            for (int r=0;r<R;r++) {
                float scale,code;
                if constexpr (Mode==2) {
                    unsigned bits=(f<2 ? d[r].x : d[r].y)>>(16*(f%2));
                    scale=__half2float(__ushort_as_half(bits & 65535));
                } else {
                    scale=f==0 ? d[r].x : f==1 ? d[r].y : f==2 ? d[r].z : d[r].w;
                }
                if constexpr (Mode==1) {
                    code=float((signed char)(q[r]>>(8*f)));
                } else if constexpr (Mode==2) {
                    unsigned bits=(f<2 ? q[r].x : q[r].y)>>(16*(f%2));
                    code=__half2float(__ushort_as_half(bits & 65535));
                } else {
                    code=f==0 ? q[r].x : f==1 ? q[r].y : f==2 ? q[r].z : q[r].w;
                }
#pragma unroll
                for (int p=0;p<T;p++) acc[p][r]+=v[p]*scale*code;
            }
        }
    }
#pragma unroll
    for (int offset=0;offset<R*T;offset+=32) {
        float vals[32];
#pragma unroll
        for (int j=0;j<32;j++) vals[j]=acc[(offset+j)/R][j%R];
        y[(first+(offset+lane)/R)*m+row+lane%R]=reduceScatter<16>(vals,lane);
    }
}

float *scratch;
void prepare(const Product &p,int arm) {
    int cells=p.n*p.m;
    switch (arm) {
        case 1: unpack<1><<<cells/(32*256),256>>>(p.w,cells,scratch); break;
        case 2: unpack<2><<<cells/(4*256),256>>>(p.w,cells,scratch); break;
        case 3: unpack<3><<<cells/(4*256),256>>>(p.w,cells,scratch); break;
    }
}

template<int N> void run(const Product &p,int arm) {
    dim3 grid(4,16,p.m/64);
    switch (arm) {
        case 0: p.launch(); break;
        case 1: project<N,1><<<grid,128>>>(p.w,scratch,p.x,p.y,p.m); break;
        case 2: project<N,2><<<grid,128>>>(p.w,scratch,p.x,p.y,p.m); break;
        case 3: project<N,3><<<grid,128>>>(p.w,scratch,p.x,p.y,p.m); break;
    }
}

void launch(const Product &p,int arm) {
    if (p.n==2048) run<2048>(p,arm);
    else run<4096>(p,arm);
}
}

#endif

int main(int argc,char **argv) try {
#ifdef QRAFT_ROW_WORDS
    using namespace row_words;
    require(argc==2,"usage: row_words check|profile|seed");
#else
    using namespace expand_q8;
    require(argc==2,"usage: expand_q8 check|profile|seed");
#endif
    string opt = argv[1];
    bool profile = opt=="profile", test = opt=="check";
    int seed = profile || test ? 0 : std::stoi(opt);
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"busy GPU");
    Arena arena;
    arena.alloc(512*MiB);
#ifdef QRAFT_ROW_WORDS
    scratch=arena.get<Byte>(2048*12288*17/16);
#else
    scratch=arena.get<float>(2048*12288*33/32);
#endif
    auto &cases = replay::cases;
    for (auto &p : cases) p.load(arena);
    for (auto &p : cases) {
        for (int arm=0;arm<4;arm++) {
            CHECK(cudaMemset(p.y,255,(p.ref.size()+64)*sizeof(float)));
            prepare(p,arm);
            launch(p,arm);
            CHECK(cudaGetLastError());
            p.check(false);
        }
    }
    if (profile || test) {
        if (profile) {
            CHECK(cudaProfilerStart());
            for (auto &p:cases) for (int arm=0;arm<4;arm++) {
                prepare(p,arm);
                launch(p,arm);
            }
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
        }
        puts("token,layer,inputs,outputs,exact_per_arm");
        for (auto &p:cases) p.check();
        return 0;
    }
    balanced_order::Clocks clocks;
    cudaEvent_t begin,ready,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&ready));
    CHECK(cudaEventCreate(&end));
    puts("seed,token,layer,inputs,outputs,exact,pass,slot,arm,us,setup_us,before_mhz,after_mhz");
    // Spread observations over the full capture rather than measuring
    // all repeats of one shape at the initial clock.
    constexpr int reps = 12;
    for (int p=-1;p<24;p++) {
        for (int i=0;i<9;i++) {
            auto &c = cases[seed%2 ? 8-i : i];
            for (int j=0;j<4;j++) {
                int arm = balanced_order::choose(p,j,seed);
                unsigned before = clocks.sm();
                CHECK(cudaEventRecord(begin));
                prepare(c,arm);
                CHECK(cudaEventRecord(ready));
                for (int rep=0;rep<reps;rep++) launch(c,arm);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                unsigned after = clocks.sm();
                float ms,setup;
                CHECK(cudaEventElapsedTime(&setup,begin,ready));
                CHECK(cudaEventElapsedTime(&ms,ready,end));
                if (p>=0) printf("%d,%d,%d,%d,%d,%zu,%d,%d,%d,%.6f,%.6f,%u,%u\n",seed,c.token,c.layer,c.n,c.m,
                                 c.ref.size(),p,j,arm,ms*1000/reps,setup*1000,before,after);
            }
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(ready));
    CHECK(cudaEventDestroy(end));
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
