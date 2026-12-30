// Use real FP32 mixer inputs from the earlier v90 captures and the
// corresponding Q5_K_M layer's raw GDN Q6 coefficients as the reference.
#include "../src/engine.cuh"
#include "../src/prompt_six.cuh"
#include <cuda_profiler_api.h>
#include <fstream>
#include <cstring>

namespace dense_six {
// Expand adjacent output rows into float4 once per window. Never round the
// decoded coefficient to half or change the lane that consumes a column.
__global__ void expandRows(B w, float4 *expanded) {
    int row=4*blockIdx.x, k=threadIdx.x/32, lane=threadIdx.x%32;
    B tile=w+size_t(row/HeadRows)*HeadBytes;
    float f[4][8];
#pragma unroll
    for (int r=0;r<4;++r) {
        int b=(row%HeadRows+r)*8+k;
        auto q=reinterpret_cast<const unsigned *>(tile)[b*32+lane];
        auto hi=reinterpret_cast<const unsigned short *>(tile+128*HeadBlocks)[b*32+lane];
        auto sc=reinterpret_cast<const uint2 *>(tile+192*HeadBlocks)[b*2+lane/16];
        float d=__half2float(reinterpret_cast<const half *>(tile+208*HeadBlocks)[b]);
#pragma unroll
        for (int j=0;j<8;++j)
            f[r][j]=d*sixValue<0>(q,hi,sc,j);
    }
#pragma unroll
    for (int j=0;j<8;++j)
        expanded[blockIdx.x*N+k*256+j*32+lane]=make_float4(f[0][j],f[1][j],f[2][j],f[3][j]);
}

// Within a column, interleave the four neighboring row products. Each
// partial sum still visits its original lane's 64 coefficients in order.
template<int T,int R,int Y,int U>
__global__ void __launch_bounds__(128,3)
expandedProduct(const float4 *__restrict__ w,const float4 *__restrict__ x,F y) {
    static_assert(R*T==64 && T%4==0 && R%4==0);
    int warp=threadIdx.x/32,l=threadIdx.x%32;
    int row=(blockIdx.y*(4/Y)+warp/Y)*R;
    int pos=(blockIdx.x*Y+warp%Y)*T;
    float sum[2][32]={};
#pragma unroll U
    for (int k=0;k<64;++k) {
        int col=k*32+l;
        float a[R],v[T];
#pragma unroll
        for (int i=0;i<R;i+=4) {
            auto z=w[(row+i)/4*N+col];
            a[i]=z.x;a[i+1]=z.y;a[i+2]=z.z;a[i+3]=z.w;
        }
#pragma unroll
        for (int i=0;i<T;i+=4) {
            auto z=x[(pos+i)/4*N+col];
            v[i]=z.x;v[i+1]=z.y;v[i+2]=z.z;v[i+3]=z.w;
        }
#pragma unroll
        for (int t=0;t<T;++t)
#pragma unroll
            for (int r=0;r<R;++r)
                sum[(t*R+r)/32][(t*R+r)%32]+=a[r]*v[t];
    }
#pragma unroll
    for (int i=0;i<2;++i)
        y[(pos+(l+i*32)/R)*M+row+l%R]=reduceScatter<16>(sum[i],l);
}

}

namespace screen246 {
using namespace dense_six;
constexpr int batch=256, arms=10;
constexpr size_t weights=M*1680ull, count=batch*M;
void run(int arm,B w,const float4 *x,float4 *wide,F out) {
    switch (arm) {
    case 0: project<16,2><<<dim3(M/8,16),128>>>(w,reinterpret_cast<C>(x),out,batch); break;
    case 1: stripe<16,4,1><<<dim3(M/16,16),128>>>(w,x,out); break;
    case 2: stripe<16,4,1><<<dim3(4,16,M/64),128>>>(w,x,out); break;
    case 3: stripe<16,4,2><<<dim3(4,16,M/64),128>>>(w,x,out); break;
    case 4: stripe<8,8,1><<<dim3(4,32,M/128),128>>>(w,x,out); break;
    case 5: expandedProduct<8,8,1,8><<<dim3(32,M/32),128>>>(wide,x,out); break;
    case 6: expandedProduct<8,8,2,8><<<dim3(16,M/16),128>>>(wide,x,out); break;
    case 7: expandedProduct<8,8,4,8><<<dim3(8,M/8),128>>>(wide,x,out); break;
    case 8: expandedProduct<16,4,2,8><<<dim3(8,M/8),128>>>(wide,x,out); break;
    case 9: expandedProduct<8,8,2,16><<<dim3(16,M/16),128>>>(wide,x,out); break;
    default: expandRows<<<M/4,256>>>(w,wide);
    }
}

void screen(Weights &model,int token,int layer,bool reverse,bool profile) {
    Arena a;
    a.alloc(192*MiB);
    auto raw=a.get<Byte>(weights),scratch=a.get<Byte>(weights);
    auto wide=reinterpret_cast<float4 *>(a.get<float>(M*N));
    auto x=reinterpret_cast<float4 *>(a.get<float>(batch*N));
    auto input=a.get<float>(batch*N),out=a.get<float>(count+64);
    auto &t=model.a.tensors.at("blk."+std::to_string(layer)+".attn_qkv_gate.weight");
    require(t.bytes==weights && t.type==Q6K,"not a Q6 GDN projection");
    CHECK(cudaMemcpy(raw,t.host,weights,cudaMemcpyHostToDevice));
    std::ifstream f("results/q8-samples/"+std::to_string(token)+"-"+std::to_string(layer)+
                    "-2048-12288.bin",std::ios::binary);
    vector<float> data(batch*N),unpacked(batch*N),ref(count),got(count+64);
    f.seekg(size_t(M)*N/32*34);
    require(bool(f.read(reinterpret_cast<char *>(data.data()),data.size()*4)),"missing v90 activation");
    for (int i=0;i<batch;++i)
        for (int j=0;j<N;++j)
            unpacked[i*N+j]=data[(i/4*N+j)*4+i%4];
    CHECK(cudaMemcpy(input,unpacked.data(),unpacked.size()*4,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x,data.data(),data.size()*4,cudaMemcpyHostToDevice));
    gemv<Q6K><<<dim3(M/4,batch),128>>>(raw,input,out,N,M,1680,nullptr,1,false,N);
    CHECK(cudaMemcpy(ref.data(),out,count*4,cudaMemcpyDeviceToHost));
    for (float v:ref) if (!std::isfinite(v)) throw std::runtime_error("non-finite reference");
    pack(raw,scratch);
    auto call=[&](int arm){run(arm,raw,x,wide,out);};
    call(arms);
    for (int i=0;i<arms;++i) {
        CHECK(cudaMemset(out,255,got.size()*4));
        call(i);
        CHECK(cudaMemcpy(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost));
        require(!std::memcmp(ref.data(),got.data(),count*4),"Q6 mismatch arm "+std::to_string(i));
        for (int j=0;j<64;++j) {
            unsigned u;
            std::memcpy(&u,&got[count+j],4);
            require(u==~0u,"overrun");
        }
    }
    if (profile) {
        CHECK(cudaProfilerStart());
        for (int i=0;i<=arms;++i) call(i);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    constexpr int repeats=6;
    for (int pass=0;pass<arms;++pass) {
        for (int slot=0;slot<=arms;++slot) {
            int arm=slot==arms?arms:(pass+(reverse?arms-1-slot:slot))%arms;
            CHECK(cudaEventRecord(start));
            for (int r=0;r<repeats;++r) call(arm);
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,start,stop));
            printf("%d,%d,%d,%d,%d,%d,%d,%.6f\n",token,layer,int(reverse),pass,slot,arm,repeats,ms*1000/repeats);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}
}

int main(int argc,char **argv) try {
    require(argc==3,"q6_prompt model-root forward|reverse|profile");
    bool rev=string(argv[2])=="reverse",profile=string(argv[2])=="profile";
    require(rev || profile || string(argv[2])=="forward","direction");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=22000*MiB,"busy GPU");
    Weights w(argv[1]);
    puts("position,layer,reverse,pass,slot,arm,repeats,us");
    int pos[]={38400,116736,181248}, layer[]={2,6,14};
    for (int i=0;i<3;++i) {
        if (profile && i!=1) continue;
        int k=rev?2-i:i;
        screen246::screen(w,pos[k],layer[k],rev,profile);
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
