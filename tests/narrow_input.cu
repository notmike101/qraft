// Actual one- and two-position Gated DeltaNet input products from the agent trace.
// Width one consumes raw FP32. Width two receives the producer's packed float4 rows.
#include "../src/engine.cuh"
#include <cuda_profiler_api.h>
#include <random>

namespace {
constexpr int mainRows = 12288, betaRows = 64, rows = mainRows + betaRows, cols = 2048;
constexpr int copies = 4, arms = 9;

// Each warp reads 16 groups of four FP16 scales per output row. Broadcast
// variants load all 64 scales as one word per lane and use warp shuffles to
// select the group. The existing kernels issue uniform uint2 loads.
template<int T, int R, int U, bool Broadcast, bool Bias>
__global__ void narrowInput(B main, B beta, C x, F y) {
    int lane = threadIdx.x & 31;
    int first = R * ((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    int row = first < mainRows ? first : first - mainRows;
    int stride = first < mainRows ? mainRows : betaRows;
    B w = first < mainRows ? main : beta;
    if (first >= mainRows)
        y += mainRows * T;
    auto q = reinterpret_cast<const unsigned *>(w) + row * (cols / 4);
    auto scales = reinterpret_cast<const uint2 *>(w + cols * stride) + row * 16;
    [[maybe_unused]] unsigned words[R];
    if constexpr (Broadcast) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            words[r] = reinterpret_cast<const unsigned *>(scales + r * 16)[lane];
    }
    float acc[R*T] = {};
#pragma unroll U
    for (int k = 0; k < 16; ++k) {
        unsigned codes[R];
        uint2 d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            codes[r] = q[r * (cols / 4) + k * 32 + lane];
            if constexpr (Broadcast) {
                d[r].x = __shfl_sync(0xffffffff, words[r], 2*k);
                d[r].y = __shfl_sync(0xffffffff, words[r], 2*k+1);
            } else
                d[r] = scales[r * 16 + k];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float4 v;
            if constexpr (T == 1) {
                C a = x + k*128 + lane;
                v = make_float4(a[0],a[32],a[64],a[96]);
            } else
                v = reinterpret_cast<const float4 *>(x)[t*512+k*32+lane];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float &z = acc[t*R+r];
                z += v.x * __half2float(__ushort_as_half(d[r].x & 65535)) * expandQ8<0,Bias>(codes[r]);
                z += v.y * __half2float(__ushort_as_half(d[r].x >> 16)) * expandQ8<1,Bias>(codes[r]);
                z += v.z * __half2float(__ushort_as_half(d[r].y & 65535)) * expandQ8<2,Bias>(codes[r]);
                z += v.w * __half2float(__ushort_as_half(d[r].y >> 16)) * expandQ8<3,Bias>(codes[r]);
            }
        }
    }
    float z = finishTile<R*T>(acc,lane);
    constexpr int step = 32 / (R*T);
    if (lane % step == 0)
        y[(lane/step/R)*stride + row + (lane/step)%R] = z;
}

template<int T>
void probe(Weights &model, int capture) {
    Arena a;
    a.alloc(160*MiB);
    auto tmp = a.get<Byte>(32*MiB);
    B main[copies], beta[copies];
    auto load = [&](B *dst, const char *name, int m) {
        auto t = model.a.tensors.at(name);
        require(t.type==Q8 && t.cols==cols && t.rows==m && t.planes==1, "projection layout");
        CHECK(cudaMemcpy(tmp,t.host,t.bytes,cudaMemcpyHostToDevice));
        for (int i=0; i<copies; ++i) {
            auto bytes = a.get<Byte>(t.bytes);
            packQ8<<<m*2,256>>>(tmp,bytes,m*16);
            dst[i] = bytes;
        }
    };
    load(main,"blk.0.attn_qkv_gate.weight",mainRows);
    load(beta,"blk.0.ssm_beta_alpha.weight",betaRows);
    std::mt19937 rng(5900+T);
    vector<float> input(T*cols), gold(T*rows+32), test(gold.size());
    for (float &v : input)
        v = (int(rng()%20001)-10000)/3911.f;
    F raw = a.get<float>(T*cols), y = a.get<float>(test.size());
    auto packed = a.get<float4>(T*cols/4);
    CHECK(cudaMemcpy(raw,input.data(),input.size()*4,cudaMemcpyHostToDevice));
    if constexpr (T==2)
        packInputs<<<dim3(4,T),128>>>(raw,packed,cols,cols);
    C x = T==1 ? raw : reinterpret_cast<C>(packed);
    auto run = [&](int id, int i) {
        switch (id) {
        case 0:
            if constexpr (T==1)
                gdnInput<<<3088,128>>>(main[i],beta[i],x,y,y+mainRows);
            else
                projectTogether<false>(nullptr,{main[i],beta[i],nullptr,y,y+T*mainRows,nullptr},
                                       x,T,packed,true,true);
            break;
#define ARM(I,R,U,B,S,D) case I: narrowInput<T,R,U,S,D><<<rows*32/(B*R),B>>>(main[i],beta[i],x,y); break
            ARM(1,1,8,128,false,false);
            ARM(2,1,8,128,true,false);
            ARM(3,2,2,128,false,false);
            ARM(4,2,2,128,true,false);
            ARM(5,2,4,128,true,false);
            ARM(6,2,4,64,true,false);
            ARM(7,2,4,128,true,true);
            ARM(8,2,2,128,false,true);
#undef ARM
        }
    };
    for (int arm=0; arm<arms; ++arm) {
        CHECK(cudaMemset(y,255,test.size()*4));
        run(arm,0);
        CHECK(cudaMemcpy(test.data(),y,test.size()*4,cudaMemcpyDeviceToHost));
        if (!arm) {
            for (int k=0;k<T*rows;++k)
                require(std::isfinite(test[k]),"invalid reference");
            gold=test;
        } else
            require(!memcmp(gold.data(),test.data(),test.size()*4),"narrow projection mismatch");
    }
    if (capture) {
        CHECK(cudaProfilerStart());
        run(0,1);
        run(capture,2);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int pass=-1;pass<12;++pass) {
        for (int j=0;j<arms;++j) {
            int arm = pass%2 ? arms-1-j : j;
            CHECK(cudaEventRecord(begin));
            for (int k=0;k<64;++k) run(arm,k%copies);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            if (pass>=0)
                printf("%d,%d,%d,%d,%.6f\n",T,pass,arm,T*rows,1000*ms/64);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc, char **argv) try {
    require(argc==1 || argc==3,"usage: narrow_input [width arm]");
    int w = argc==3 ? std::stoi(argv[1]) : 0;
    int arm = argc==3 ? std::stoi(argv[2]) : 0;
    require(argc==1 || ((w==1 || w==2) && arm>0 && arm<arms),"invalid probe");
    Weights model("C:/models/Qwen4-35B-A3B");
    puts("width,pass,arm,exact,us");
    if (w!=2) probe<1>(model,arm);
    if (w!=1) probe<2>(model,arm);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
