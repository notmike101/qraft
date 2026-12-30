// Real Dynamic 3.5 Q8_0 output. Keep FP32 operands, FMA order and lane reduction.
#include "../src/linear.cuh"
#include <random>

constexpr int cols = 2048, vocab = 248320;
__global__ void diskOrder(B w, C x, F y) {
    int row = blockIdx.x * 4 + threadIdx.x/32, lane = threadIdx.x%32;
    int t = blockIdx.y;
    float sum = 0;
    for (int k = 0; k < cols; k += 32) {
        B p = w + (row * cols + k)/32 * 34;
        sum += x[t * cols + k + lane] * hf(p) * static_cast<signed char>(p[2+lane]);
    }
    sum = warpSum(sum);
    if (!lane) y[t*vocab+row] = sum;
}
template<int T>
void candidate(int shape, B w, C x, F y, float4 *scratch) {
    if (shape==1) launchPanel<cols,T,1,4,128>(0,w,x,y,vocab,cols,scratch);
    else if (shape==2) launchPanel<cols,T,2,4,128>(0,w,x,y,vocab,cols,scratch);
    else launchPanel<cols,T,2,2,64>(0,w,x,y,vocab,cols,scratch);
}
int main(int argc, char **argv) try {
    require(argc==2,"head228 model directory");
    Weights model(argv[1]);
    auto &lm = model.a.tensors.at("output.weight");
    require(lm.bytes==size_t(cols/32*34)*vocab && lm.type==Q8,"head format");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>23000ull*1024*1024,"busy");
    Byte *raw, *packed;
    float *x, *y;
    float4 *scratch;
    CHECK(cudaMalloc(&raw,lm.bytes));
    CHECK(cudaMalloc(&packed,lm.bytes));
    CHECK(cudaMalloc(&x,8*cols*sizeof(float)));
    CHECK(cudaMalloc(&scratch,8*cols*sizeof(float)));
    CHECK(cudaMalloc(&y,8*vocab*sizeof(float)));
    CHECK(cudaMemcpy(raw,lm.host,lm.bytes,cudaMemcpyHostToDevice));
    packQ8<<<vocab*2,256>>>(raw,packed,vocab*16);
    lm.gpu = packed;
    prefill.packed = true;
    prefill.panels = true;
    prefill.verifyScratch = scratch;
    std::mt19937 gen(228);
    std::uniform_real_distribution<float> sample(-2,2);
    vector<float> input(8*cols), ref(8*vocab), actual(8*vocab);
    cudaEvent_t start,end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    puts("pass,width,shape,repeats,mean_ms,exact_logits");
    for (int pass=0; pass<4; ++pass) {
        for (auto &v : input) v = sample(gen);
        CHECK(cudaMemcpy(x,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
        diskOrder<<<dim3(vocab/4,8),128>>>(raw,x,y);
        CHECK(cudaMemcpy(ref.data(),y,ref.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for (int n : {1,2,3,4,6,8}) {
            for (int i=0; i<4; ++i) {
                int shape = pass%2 ? 3-i : i;
                auto run = [&] {
                    if (!shape) return linear(0,lm,x,y,n);
                    switch (n) {
                    case 1: return candidate<1>(shape,packed,x,y,scratch);
                    case 2: return candidate<2>(shape,packed,x,y,scratch);
                    case 3: return candidate<3>(shape,packed,x,y,scratch);
                    case 4: return candidate<4>(shape,packed,x,y,scratch);
                    case 6: return candidate<6>(shape,packed,x,y,scratch);
                    case 8: return candidate<8>(shape,packed,x,y,scratch);
                    }
                };
                CHECK(cudaMemset(y,0xff,ref.size()*sizeof(float)));
                run();
                CHECK(cudaMemcpy(actual.data(),y,n*vocab*sizeof(float),cudaMemcpyDeviceToHost));
                require(!memcmp(actual.data(),ref.data(),n*vocab*sizeof(float)),"logits differ");
                constexpr int repeats = 32;
                CHECK(cudaEventRecord(start));
                for (int r=0; r<repeats; ++r) run();
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                float elapsed;
                CHECK(cudaEventElapsedTime(&elapsed,start,end));
                printf("%d,%d,%d,%d,%.7f,%d\n",pass,n,shape,repeats,elapsed/repeats,n*vocab);
            }
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
    CHECK(cudaFree(scratch));
    CHECK(cudaFree(raw));
    CHECK(cudaFree(packed));
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"error: %s\n",e.what());
    return 1;
}
