// Probe the complete prompt residual mixer, including both Q8 products.
// The v85 control and all alternatives use the same weights and lane order.
#include "../src/engine.cuh"
#include <cuda_profiler_api.h>
#include <random>

namespace packed_norm {
constexpr int features = 8192, branches = 4, width = 2048;
constexpr int arms = 4, count = 4, guard = 32;

// One block processes the same branch across four adjacent positions.
// Keep the original eight terms per thread, then the same two XOR trees.
template<bool Plain>
__global__ void normalize(C x, C weight, float4 *packed, F plain) {
    __shared__ float partial[4][8];
    int i = threadIdx.x, lane = i%32, k = blockIdx.x%4;
    int row = blockIdx.x/4;
    float val[4][8], scale[4];
#pragma unroll
    for (int p=0; p<4; ++p) {
        float sum = 0;
#pragma unroll
        for (int j=0; j<8; ++j) {
            float v = x[(row*4+p)*features+k*width+j*256+i];
            val[p][j] = v;
            sum += v*v;
        }
        float s = warpSum(sum);
        if (!lane) partial[p][i/32] = s;
    }
    __syncthreads();
#pragma unroll
    for (int p=0; p<4; ++p) {
        float t = lane<8 ? partial[p][lane] : 0.f;
        scale[p] = rsqrtf(warpSum(t)/width+1e-6f);
    }
#pragma unroll
    for (int j=0; j<8; ++j) {
        int col = k*width+j*256+i;
        float w = weight[col], v[4];
#pragma unroll
        for (int p=0; p<4; ++p) {
            v[p] = val[p][j]*scale[p]*w;
            if constexpr (Plain)
                plain[(row*4+p)*features+col] = v[p];
        }
        packed[row*features+col] = make_float4(v[0],v[1],v[2],v[3]);
    }
}

__global__ void combine(const float4 *panel, C gate, F y) {
    int col = blockIdx.x*256+threadIdx.x, row = blockIdx.y;
    float acc[4] = {};
#pragma unroll
    for (int k=0; k<4; ++k) {
        int j = k*width+col;
        float4 v = panel[row*features+j];
        float values[] = {v.x,v.y,v.z,v.w};
#pragma unroll
        for (int p=0; p<4; ++p)
            acc[p] += values[p]*sig(gate[(row*4+p)*features+j]);
    }
#pragma unroll
    for (int p=0; p<4; ++p)
        y[(row*4+p)*width+col] = acc[p]*.25f;
}

__global__ void activatePositions(F low, float4 *packed) {
    int i = threadIdx.x, row = blockIdx.x;
    float v[4];
#pragma unroll
    for (int p=0; p<4; ++p) {
        int j = (row*4+p)*260+i;
        v[p] = silu(low[j]*.25f);
        low[j] = v[p];
    }
    packed[row*256+i] = make_float4(v[0],v[1],v[2],v[3]);
}

struct WeightsView { B down, up; C norm; };
struct ScratchView { F x, plain, panel, low, gate, y; };

void mixer(int arm, const WeightsView &w, ScratchView a, int b) {
    bool single = arm>=2;
    auto packed = reinterpret_cast<float4 *>(single ? a.plain : a.panel);
    if (arm==0) {
        norm<<<4*b,256>>>(a.x,w.norm,a.plain,width,branches);
        zipProjection<8192,4,4,8,2,5,1>(nullptr,w.down,a.plain,a.low,a.panel,260,b);
    } else {
        if (single)
            normalize<false><<<b,256>>>(a.x,w.norm,packed,nullptr);
        else
            normalize<true><<<b,256>>>(a.x,w.norm,packed,a.plain);
        zippedPrompt<8192,4,4,8,2,5,false><<<dim3(1,b/8,17),128>>>(w.down,packed,a.low,260);
    }
    if (arm==3) {
        auto panel = reinterpret_cast<float4 *>(a.panel);
        activatePositions<<<b/4,256>>>(a.low,panel);
        zippedPrompt<256,4,4,16,2,4,false><<<dim3(4,b/16,128),128>>>(w.up,panel,a.gate,8192);
    } else {
        activate<<<b,256>>>(a.low,260);
        zipProjection<256,4,4,16,2,4,4,false,260>(nullptr,w.up,a.low,a.gate,a.panel,8192,b);
    }
    if (single)
        combine<<<dim3(8,b/4),256>>>(packed,a.gate,a.y);
    else
        mix<<<dim3(8,b),256>>>(a.plain,a.gate,a.y);
}

void measure(Weights &model, int seed, int b, bool capture) {
    Arena arena;
    arena.alloc(192*MiB);
    auto raw = arena.get<Byte>(3*MiB);
    WeightsView w[count];
    for (int j=0;j<count;++j) {
        string prefix = "blk."+std::to_string(j*13)+(j%2 ? ".hc_ffn_" : ".hc_attn_");
        auto weight = [&](string key,int n,int m) {
            auto t = model.a.tensors.at(prefix+key+".weight");
            require(t.type==Q8 && t.rows==m && t.cols==n && t.bytes==size_t(n*m/32)*34,"Q8 shape");
            auto dst = arena.get<Byte>(t.bytes);
            CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
            packQ8<<<n*m/1024,256>>>(raw,dst,n*m/128);
            return dst;
        };
        auto t = model.a.tensors.at(prefix+"norm.weight");
        require(t.bytes==features*4 && t.type==F32,"norm shape");
        F f = arena.get<float>(features);
        CHECK(cudaMemcpy(f,t.host,t.bytes,cudaMemcpyHostToDevice));
        w[j] = {weight("down_inject",8192,260),weight("up",256,8192),f};
    }
    int n = b*features;
    auto buf = [&](int elements) { return arena.get<float>(elements+guard); };
    ScratchView a{buf(n),buf(n),buf(n),buf(b*260),buf(n),buf(b*width)};
    vector<float> x(n);
    std::mt19937 random(seed+b);
    for (auto &v : x) v = (int(random()%50001)-25000)/13713.f;
    // Include zero branches and nonuniform magnitudes in every run.
    std::fill_n(x.begin(),width,0.f);
    for (int i=width;i<width*2;++i) x[i] *= .00001f;
    CHECK(cudaMemcpy(a.x,x.data(),n*4,cudaMemcpyHostToDevice));
    int lengths[] = {n,n,b*260,n,b*width};
    F ptr[] = {a.plain,a.panel,a.low,a.gate,a.y};
    for (int j=0;j<count;++j) {
        vector<float> reference;
        for (int arm=0;arm<arms;++arm) {
            for (int k=0;k<5;++k) CHECK(cudaMemset(ptr[k],255,(lengths[k]+guard)*4));
            mixer(arm,w[j],a,b);
            vector<float> out;
            for (int k=0;k<5;++k) {
                int size = lengths[k];
                vector<float> got(size+guard);
                CHECK(cudaMemcpy(got.data(),ptr[k],got.size()*4,cudaMemcpyDeviceToHost));
                for (int t=size;t<size+guard;++t) {
                    unsigned word;
                    memcpy(&word,&got[t],4);
                    require(word==~0u,"mixer fence");
                }
                if (k==1) continue; // transient product scratch
                for (int i=0;i<size;++i) {
                    int idx = k==0 && arm>=2 ? (i/features/4*features+i%features)*4+i/features%4 : i;
                    require(std::isfinite(got[idx]),"missing mixer output");
                    out.push_back(got[idx]);
                }
            }
            if (!arm) reference.swap(out);
            else require(reference.size()==out.size() && !memcmp(reference.data(),out.data(),out.size()*4),
                         "mixer mismatch");
        }
    }
    if (capture) {
        CHECK(cudaProfilerStart());
        for (int i=0;i<arms;++i) mixer(i,w[0],a,b);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int pass=-2;pass<20;++pass) {
        for (int i=0;i<arms;++i) {
            int arm = (seed+pass)%2 ? arms-1-i : i;
            CHECK(cudaEventRecord(begin));
            for (int rep=0;rep<8;++rep) mixer(arm,w[rep%count],a,b);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            if (pass>=0)
                printf("%d,%d,%d,%d,%d,%d,%.6f\n",seed,b,pass,arm,i,b*(2*features+260+width),ms/8);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc, char **argv) try {
    require(argc==2 || (argc==3 && string(argv[2])=="profile"),"usage: packed_norm seed [profile]");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    int seed = std::stoi(argv[1]);
    puts("seed,batch,pass,arm,order,exact,ms");
    packed_norm::measure(model,seed,256,argc==3);
    if (argc==2) packed_norm::measure(model,seed,240,false);
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
