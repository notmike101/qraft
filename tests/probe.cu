#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#define CK(x)                                                                                                  \
    do {                                                                                                       \
        auto rc = (x);                                                                                         \
        if (rc)                                                                                                \
            throw std::runtime_error(cudaGetErrorString(rc));                                                  \
    } while (0)
__global__ void streamCopy(float *to, const float *from, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n)
        to[i] = from[i] + 1;
}
int main() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    size_t f, t;
    CK(cudaMemGetInfo(&f, &t));
    printf("%s sm%d%d %d SM free %zu total %zu bus %d L2 %d\n", p.name, p.major, p.minor, p.multiProcessorCount,
           f, t, p.memoryBusWidth, p.l2CacheSize);
    if (f < 1024ull * 1024 * 1024)
        return 2;
    constexpr int n = 1 << 24;
    float *x, *y, *h;
    CK(cudaMalloc(&x, n * 4));
    CK(cudaMalloc(&y, n * 4));
    CK(cudaMallocHost(&h, n * 4));
    CK(cudaMemset(x, 0, n * 4));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto bench = [&](const char *name, int bytes, int reps, auto fn) {
        fn();
        CK(cudaEventRecord(a));
        for (int i = 0; i < reps; i++)
            fn();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        printf("%s %d B %d reps %.3f us %.3f GB/s\n", name, bytes, reps, 1000 * ms / reps,
               bytes * reps / (1e6 * ms));
    };
    bench("stream", n * 8, 12, [&] { streamCopy<<<n / 256, 256>>>(y, x, n); });
    CK(cudaMemcpy(h, y, n * 4, cudaMemcpyDeviceToHost));
    if (h[n - 1] != 1)
        return 1;
    for (int sz : {4, 1152, 4096, 65536, 1048576, n * 4}) {
        int reps = sz > 1048576 ? 24 : 512;
        bench("H2D", sz, reps, [&] { CK(cudaMemcpyAsync(x, h, sz, cudaMemcpyHostToDevice)); });
        bench("D2H", sz, reps, [&] { CK(cudaMemcpyAsync(h, x, sz, cudaMemcpyDeviceToHost)); });
    }
    CK(cudaFreeHost(h));
    CK(cudaFree(x));
    CK(cudaFree(y));
}
