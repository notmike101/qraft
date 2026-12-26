#include "../src/engine.cuh"
#include <cublasLt.h>
#include <cuda_profiler_api.h>
#include <random>
#include <cmath>
#include <numeric>
#define BLAS(x) require((x) == CUBLAS_STATUS_SUCCESS, #x)
template <class Fn> double measure(const char *label, int reps, Fn fn) {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    fn();
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < reps; i++)
        fn();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    printf("%s reps=%d us=%.4f\n", label, reps, 1000. * ms / reps);
    return 1000. * ms / reps;
}
__global__ void unpackQ8(B w, half *a, int count) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= count)
        return;
    B block = w + (i / 32) * 34;
    a[i] = __float2half(hf(block) * ((const signed char *)block)[2 + i % 32]);
}
__global__ void unpackRows(B data, F x) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = lookup(data, i);
}
void gathers(Weights &w) {
    std::mt19937 rng(67);
    constexpr int count = 4096;
    vector<std::array<int, 16>> rows;
    for (int i = 0; i < count; i++)
        rows.push_back(w.hash(rng() % 248044, rng() % 248044, rng() % 248044));
    Arena a, b;
    a.alloc(8 * MiB, true);
    b.alloc(8 * MiB);
    Byte *stage = a.get<Byte>(count * 1152);
    Byte *copy = b.get<Byte>(count * 1152);
    F y = b.get<float>(256 * 2048);
    auto read = [&](int i, Byte *dest) {
        for (int j = 0; j < 16; j++)
            memcpy(dest + j * 72, w.table->host + size_t(rows[i][j]) * 72, 72);
    };
    for (int rep = 0; rep < 4; rep++) {
        double t = now();
        for (int i = 0; i < count; i++)
            read(i, stage + i * 1152);
        printf("gather rep=%d rows=%d us_per_token=%.4f checksum=%d\n", rep, count * 16,
               (now() - t) * 1e6 / count, int(stage[rep]));
    }
    for (int n : {1, 16, 256}) {
        printf("PLE batch=%d\n", n);
        measure("mapped", 300, [&] { unpackRows<<<n * 8, 256>>>(stage, y); });
        measure("pinned_h2d", 300, [&] {
            CHECK(cudaMemcpyAsync(copy, stage, n * 1152, cudaMemcpyHostToDevice));
            unpackRows<<<n * 8, 256>>>(copy, y);
        });
        for (bool mapped : {false, true}) {
            double t = now();
            for (int j = 0; j < 256; j++) {
                read(j, stage);
                if (!mapped)
                    CHECK(cudaMemcpyAsync(copy, stage, 1152, cudaMemcpyHostToDevice));
                unpackRows<<<8, 256>>>(mapped ? stage : copy, y);
                CHECK(cudaDeviceSynchronize());
            }
            printf("dependent mapped=%d reps=256 us=%.4f\n", mapped, (now() - t) * 1e6 / 256);
        }
    }
}
int main(int argc,char** argv) try {
    string profile=argc>1?argv[1]:"";
    size_t avail, total;
    CHECK(cudaMemGetInfo(&avail, &total));
    require(avail > 2048 * MiB, "GPU busy");
    Weights w("C:/models/Qwen4-35B-A3B");
    gathers(w);
    {
        Input *in;
        F x;
        int *ids;
        CHECK(cudaMallocManaged(&in, sizeof(Input)));
        CHECK(cudaMallocManaged(&x, 57500 * sizeof(float)));
        CHECK(cudaMallocManaged(&ids, 512 * sizeof(int)));
        for (int i = 0; i < 57500; i++)
            x[i] = float((i * 15877) % 65521);
        for (int n : {8192, 37500, 57500}) {
            printf("index_blocks=%d\n", n);
            in->pos = 4 * n - 1;
            auto select = [&](bool fast) { selectBlocks<<<1, 256>>>(in, x, n, ids, fast); };
            measure("serial", 8, [&] { select(false); });
            vector<int> reference(ids, ids + 512);
            measure("ballot", 8, [&] { select(true); });
            require(std::equal(reference.begin(), reference.end(), ids), "block ids");
        }
        CHECK(cudaFree(ids));
        CHECK(cudaFree(x));
        CHECK(cudaFree(in));
    }
    Arena a;
    a.alloc(640 * MiB);
    auto t = w.a.tensors.at("blk.0.attn_qkv_gate.weight");
    int k = t.cols, m = t.rows;
    Byte *packed = a.get<Byte>(t.bytes);
    t.gpu = packed;
    CHECK(cudaMemcpy(packed, t.host, t.bytes, cudaMemcpyHostToDevice));
    half *A = a.get<half>(m * k), *B16 = a.get<half>(256 * k);
    F x = a.get<float>(256 * k), y = a.get<float>(256 * m);
    vector<half> hx(k * 256);
    vector<float> fx(k * 256);
    for (int i = 0; i < k * 256; i++)
        fx[i] = __half2float(hx[i] = __float2half(sinf(i * .021f)));
    CHECK(cudaMemcpy(B16, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x, fx.data(), fx.size() * 4, cudaMemcpyHostToDevice));
    auto unpack = [&] { unpackQ8<<<m * k / 256, 256>>>(packed, A, m * k); };
    measure("unpack_half", 20, unpack);
    cublasLtHandle_t handle;
    BLAS(cublasLtCreate(&handle));
    cublasLtMatmulDesc_t op;
    BLAS(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans = CUBLAS_OP_T;
    BLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    for (int n : {1, 4, 32, 256}) {
        printf("Q8 GEMM m=%d n=%d k=%d\n", m, n, k);
        int reps = n <= 32 ? 20 : 6;
        prefill.reuse = false;
        measure("warp", reps, [&] { linear(nullptr, t, x, y, n); });
        vector<float> expected(m * n);
        CHECK(cudaMemcpy(expected.data(), y, expected.size() * 4, cudaMemcpyDeviceToHost));
        prefill.reuse = true;
        measure("tile", reps, [&] { linear(nullptr, t, x, y, n); });
        vector<float> actual(m * n);
        CHECK(cudaMemcpy(actual.data(), y, actual.size() * 4, cudaMemcpyDeviceToHost));
        require(actual == expected, "tile mismatch");
        cublasLtMatrixLayout_t left, right, result;
        BLAS(cublasLtMatrixLayoutCreate(&left, CUDA_R_16F, k, m, k));
        BLAS(cublasLtMatrixLayoutCreate(&right, CUDA_R_16F, k, n, k));
        BLAS(cublasLtMatrixLayoutCreate(&result, CUDA_R_32F, m, n, m));
        float alpha = 1, beta = 0;
        auto mm = [&] {
            BLAS(cublasLtMatmul(handle, op, &alpha, A, left, B16, right, &beta, y, result, y, result, nullptr,
                                nullptr, 0, nullptr));
        };
        if(profile=="tensor"&&n==256){
            mm();
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStart());
            mm();
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
        }
        measure("lt_half", reps, mm);
        measure("lt_with_unpack", reps, [&] {
            unpack();
            mm();
        });
        CHECK(cudaMemcpy(actual.data(), y, actual.size() * 4, cudaMemcpyDeviceToHost));
        float maxerr = 0;
        for (int j = 0; j < m * n; j++)
            maxerr = std::max(maxerr, std::abs(actual[j] - expected[j]));
        printf("half_max_error=%.8g\n", maxerr);
        cublasLtMatrixLayoutDestroy(left);
        cublasLtMatrixLayoutDestroy(right);
        cublasLtMatrixLayoutDestroy(result);
    }
    cublasLtMatmulDescDestroy(op);
    cublasLtDestroy(handle);
    for (const char *key : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight",
                            "blk.25.ffn_down_exps.weight", "output.weight"}) {
        auto mat = w.a.tensors.at(key);
        Arena z;
        z.alloc(mat.bytes + 512);
        auto ptr = z.get<Byte>(mat.bytes);
        mat.gpu = ptr;
        CHECK(cudaMemcpy(ptr, mat.host, mat.bytes, cudaMemcpyHostToDevice));
        int *idx = a.get<int>(8);
        int experts[] = {0, 25, 49, 192, 225, 48, 177, 240};
        CHECK(cudaMemcpy(idx, experts, 32, cudaMemcpyHostToDevice));
        double us = measure(
            key, 32, [&] { linear(nullptr, mat, x, y, 1, mat.planes == 1 ? nullptr : idx, mat.cols == 512); });
        printf("active_GBs=%.3f\n", mat.bytes * (mat.planes == 1 ? 1. : 8. / 256) / (us * 1000));
    }
    return 0;
} catch (const std::exception &ex) {
    fprintf(stderr, "error %s\n", ex.what());
    return 1;
}
