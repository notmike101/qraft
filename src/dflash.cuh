#pragma once
// Experimental block proposer. Only the target sampler can emit tokens.
#include "engine.cuh"
#include "code_rows.h"
#include "selector.h"
#include <cublas_v2.h>
#include <cuda_profiler_api.h>
#include <sstream>
#include <random>
#include <numeric>
namespace proposal {
#include "draft_gqa.cuh"
#include "draft_window.cuh"
using bf = __nv_bfloat16;
#include "draft_mma.cuh"
constexpr int D = 2048, N = 248320, L = 2560;
__global__ void cast(C src, bf *dst) {
    int i = blockIdx.x * 256 + threadIdx.x;
    dst[i] = __float2bfloat16(src[i]);
}
__global__ void embed(B table, F x) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = embeddingValue(table + embedBytes * (i >= D), i % D);
}
__global__ void head(B p, bf *weights) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if constexpr (outputType == Q8)
        weights[i] = __float2bfloat16(embeddingValue(p, i));
    else
        weights[i] = __float2bfloat16(kWeight<Q6K>(p + blockIdx.x * 210, threadIdx.x / 32, threadIdx.x % 32));
}
__global__ void rms(C x, const bf *w, F y, int width) {
    int base = blockIdx.x * width;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum += x[base + i] * x[base + i];
    float inv = rsqrtf(reduce(sum) / width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        y[base + i] = x[base + i] * inv * __bfloat162float(w[i]);
}
// The last draft request owns params until the next draft starts. Stage
// just the accepted feature rows and scatter the new key/value rows back
// at the request offset so the graph can replay at different positions.
__global__ void stageAccepted(const bf *src, bf *dst, const int2 *args) {
    int i = blockIdx.x * 256 + threadIdx.x;
    ((uint4 *)dst)[i] = ((const uint4 *)src)[(2048 + args->y) * 5 * D / 8 + i];
}
__global__ void publishAccepted(C key, C value, F keys, F values, const int2 *args) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int j = (2048 + args->y) * 256 + i;
    keys[j] = key[i];
    values[j] = value[i];
}
__global__ void rotate(F x, int pos, int heads, const int2 *args = nullptr) {
    if (args)
        pos += args->y;
    int j = threadIdx.x, i = blockIdx.x * 128 + j;
    float a = x[i], b = x[i + 64], s, c;
    sincosf((pos + blockIdx.x / heads) * powf(1e7f, -float(j) / 64), &s, &c);
    x[i] = a * c - b * s;
    x[i + 64] = a * s + b * c;
}
__global__ void conv(C in, C change, const bf *base, F out, int side) {
    int i = blockIdx.x * 256 + threadIdx.x, t = i / D, j = i % D;
    int d = t * 512 + side * 256 + j / 16, b = side * 4096 + j;
    float y = (__bfloat162float(base[b]) + change[d]) * in[i];
    if (t)
        y += (__bfloat162float(base[b + D]) + change[d + 128]) * in[i - D];
    if (side)
        out[i] += y;
    else
        out[i] = y;
}
__global__ void gate(F g, C u) {
    int i = blockIdx.x * 256 + threadIdx.x;
    g[i] = silu(g[i]) * u[i];
}
#include "draft_stage.cuh"
#include "draft_join.cuh"
// The history buffer can contain later teacher-forced rows. The key index
// below is always less than the anchor. The new masked block attends to itself.
__global__ void attention(C q, C k, C v, C pastK, C pastV, F out, const int2 *args) {
    int anchor = args->y;
    int task = blockIdx.x, t = task / 16, h = (task % 16) / 8, l = threadIdx.x % 32;
    int start = anchor + t + 1, end = anchor + 2048;
    __shared__ float scores[2056], mx;
    float top = -INFINITY;
    for (int i = threadIdx.x / 32; i < end - start + 8; i += 8) {
        int p = i + start;
        C key = (p < end ? pastK + 256 * p : k + 256 * (p - end)) + 128 * h;
        float dot = 0;
        for (int j = l; j < 128; j += 32)
            dot += key[j] * q[task * 128 + j];
        float s = warpSum(dot) * .0883883476483f;
        if (!l)
            scores[i] = s;
        top = fmaxf(top, s);
    }
    __shared__ float peaks[8];
    if (!l)
        peaks[threadIdx.x / 32] = top;
    __syncthreads();
    if (!threadIdx.x) {
        for (int i = 0; i < 8; i++)
            top = fmaxf(top, peaks[i]);
        mx = top;
    }
    __syncthreads();
    float total = 0;
    for (int i = threadIdx.x; i < end - start + 8; i += 256)
        total += (scores[i] = expf(scores[i] - mx));
    float inv = 1.f / reduce(total);
    int j = threadIdx.x % 128;
    float sum = 0;
    for (int p = start + threadIdx.x / 128; p < end + 8; p += 2) {
        C row = p < end ? pastV + p * 256 : v + (p - end) * 256;
        sum += row[h * 128 + j] * scores[p - start];
    }
    __shared__ float partial[128];
    if (threadIdx.x >= 128)
        partial[j] = sum;
    __syncthreads();
    if (threadIdx.x < 128)
        out[task * 128 + j] = (sum + partial[j]) * inv;
}
// Parallelize the key scan across 16 CTAs per query and expose
// independent value loads. Preserve key, softmax and value sum order.
__global__ void dotScores(C q, C k, C history, F out, const int2 *args) {
    int task = blockIdx.y, t = task / 16, h = (task % 16) / 8, l = threadIdx.x % 32;
    int start = args->y + t + 1, n = 2047 - t;
    float query[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
        query[j] = q[task * 128 + j * 32 + l];
#pragma unroll 4
    for (int i = blockIdx.x * 8 + threadIdx.x / 32; i < n + 8; i += 128) {
        C key = (i < n ? history + (start + i) * 256 : k + (i - n) * 256) + h * 128;
        float v = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            v += key[j * 32 + l] * query[j];
        float s = warpSum(v) * .0883883476483f;
        if (!l)
            out[task * 2056 + i] = s;
    }
}
__global__ void gatherValues(C raw, C v, C history, F out, const int2 *args) {
    int task = blockIdx.x, t = task / 16, h = (task % 16) / 8, i = threadIdx.x, j = i % 128;
    int start = args->y + t + 1, n = 2047 - t;
    __shared__ float scores[2056], peaks[256], partial[128];
    float top = -INFINITY;
    for (int a = i; a < n + 8; a += 256) {
        float val = raw[task * 2056 + a];
        top = fmaxf(top, val);
        scores[a] = val;
    }
    peaks[i] = top;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (i < step)
            peaks[i] = fmaxf(peaks[i], peaks[i + step]);
        __syncthreads();
    }
    float total = 0;
    for (int a = i; a < n + 8; a += 256)
        total += (scores[a] = expf(scores[a] - peaks[0]));
    float inv = 1.f / reduce(total);
    float sum = 0;
    C base = history + start * 256 + h * 128 + j;
    int p = i / 128;
    // Every sliding window contains at least 2040 past positions.
    for (; p < 2016; p += 32) {
#pragma unroll
        for (int r = 0; r < 16; r++)
            sum += base[(p + 2 * r) * 256] * scores[p + 2 * r];
    }
    for (; p < n; p += 2)
        sum += base[p * 256] * scores[p];
    for (; p < n + 8; p += 2)
        sum += v[(p - n) * 256 + h * 128 + j] * scores[p];
    if (i >= 128)
        partial[j] = sum;
    __syncthreads();
    if (i < 128)
        out[task * 128 + j] = (sum + partial[j]) * inv;
}
// Each of 970 groups contains 256 logits. Take 16 from every group.
__global__ void shortlist(C logits, MaxPair *list, const int *ids) {
    int i = threadIdx.x, j = blockIdx.x * 256 + i;
    MaxPair x{logits[blockIdx.y * gridDim.x * 256 + j], ids ? ids[j] : j};
    __shared__ MaxPair warp[8], pick;
    for (int k = 0; k < 16; k++) {
        MaxPair a = warpBest(x);
        if (i % 32 == 0)
            warp[i / 32] = a;
        __syncthreads();
        if (i < 32) {
            MaxPair v = warpBest(i < 8 ? warp[i] : MaxPair{-INFINITY, INT_MAX});
            if (!i)
                list[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + k] = pick = v;
        }
        __syncthreads();
        if (x.id == pick.id)
            x.value = -INFINITY;
        __syncthreads();
    }
}
// Merge sorted top-16 runs. The next largest value is always the first
// unconsumed value of one of the runs. Ties prefer the lower vocabulary ID.
__global__ void mergeRuns(const MaxPair *runs, MaxPair *out, int groups) {
    __shared__ MaxPair warp[32], best;
    int i = threadIdx.x, lane = i % 32;
    int cursor = 0;
    MaxPair value = i < groups ? runs[(blockIdx.x * groups + i) * 16] : MaxPair{-INFINITY, INT_MAX};
    for (int rank = 0; rank < 16; rank++) {
        MaxPair winner = warpBest(value);
        if (!lane)
            warp[i / 32] = winner;
        __syncthreads();
        if (i < 32) {
            MaxPair pick = warpBest(warp[i]);
            if (!i)
                out[blockIdx.x * 16 + rank] = best = pick;
        }
        __syncthreads();
        if (value.id == best.id && rank < 15)
            value = runs[(blockIdx.x * groups + i) * 16 + (++cursor)];
        __syncthreads();
    }
}
// A target-only step has no draft graph to transfer the new position.
// Queue by value so an earlier publication still sees its own offset.
__global__ void setHistoryOffset(int2 *params, int offset) {
    params->y = offset;
}
struct Result {
    MaxPair top[7 * 16];
    float hidden[7 * 256];
};
struct Probe {
    string root;
    int vocab = N;
    int *vocabIds = nullptr;
    bool splitAttention = false, groupedScores = false, tensorWindow = false;
    double confidence[7] = {};
    bool laneSelector = false, checkSelector = false;
    size_t compared = 0;
    F attentionScratch;
    int2 *params, *request;
    Result *answer;
    MaxPair *reduced;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t graph = nullptr, acceptGraphs[9] = {};
    std::map<string, std::pair<bf *, size_t>> weights;
    Arena a;
    cublasHandle_t handle;
    Byte *table, *row;
    // Only bulk prompt projections may borrow the idle verification journal.
    // Accepted-token graphs always own space for 8 rows of 5 concatenated taps.
    static constexpr int liveRows = 8 * 5;
    static constexpr size_t rowBytes = D * (2 * sizeof(float) + sizeof(bf));
    Byte *bulkWorkspace = nullptr;
    size_t released = 0;
    int workRows = L;
    B embeddings;
    B packedProjection = nullptr;
    bf *projection, *feature, *scratch;
    F x, y, z, change, q, k, v, g, u, pastK, pastV, logits, h;
    MaxPair *list;
    vector<bf> pred, succ;
    bf *w(const string &key, size_t size) {
        auto item = weights.at(key);
        require(item.second == size, "wrong shape: " + key);
        return item.first;
    }
    void upload(void *to, const void *from, size_t n) {
        CHECK(cudaMemcpy(to, from, n, cudaMemcpyHostToDevice));
    }
    int historyRows, prefixLength;
    Probe(Weights &model, string rootDir, int vocabSize, const vector<int> *prompt = nullptr, int base = 150000,
          int suffix = 512, bool borrow = false, bool shareHead = false,
          const vector<string> *codePieces = nullptr, const vector<int> &source = {}, bool leanReserve = false)
        : root(rootDir), vocab(vocabSize), historyRows(2048 + suffix), prefixLength(base) {
        require(base >= 2048 && suffix >= 512 && suffix <= 16384, "draft history");
        require(vocab >= 256 && vocab <= N && vocab % 256 == 0, "proposal vocabulary");
        CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CHECK(cudaMallocHost(&request, sizeof(int2)));
        CHECK(cudaMallocHost(&answer, sizeof(Result)));
        require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublas");
        require(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS, "draft stream");
        CHECK(cudaMallocHost(&row, embedBytes));
        workRows = borrow ? liveRows : L;
        released = size_t(L - workRows) * rowBytes;
        if (leanReserve) {
            // Keep 644 MiB of fixed space plus the actual vocabulary-dependent
            // ID and seven logit rows. Arena::get still checks every allocation.
            // Return the slack to the guard, not to elastic bank padding.
            constexpr size_t row = sizeof(int) + 7 * sizeof(float);
            static_assert(N * row <= 16 * MiB);
            released += 16 * MiB - size_t(vocab) * row;
        }
        a.alloc(660 * MiB - released + (shareHead ? 0 : size_t(vocab) * 4096) +
                size_t(historyRows - L) * (5 * D * sizeof(bf) + 10 * 256 * sizeof(float)));
        attentionScratch = a.get<float>(128 * 2056);
        params = a.get<int2>(1);
        reduced = a.get<MaxPair>(7 * 16);
        std::ifstream map("results/v2-taps/manifest.txt"),
            data("C:/models/Qwen4-35B-A3B/DFlash2/model.safetensors", std::ios::binary);
        size_t start, n;
        string key;
        while (map >> key >> start >> n) {
            require(n <= N * 256, "oversize tensor");
            vector<bf> block(n);
            data.seekg(start);
            data.read((char *)block.data(), 2 * n);
            require(data.good(), "draft weight read");
            if (key == "candidate_selector.predecessor_codebook")
                pred.swap(block);
            else if (key == "candidate_selector.successor_codebook")
                succ.swap(block);
            else {
                auto p = a.get<bf>(n);
                weights[key] = {p, n};
                upload(p, block.data(), n * 2);
            }
        }
        require(pred.size() == N * 256 && succ.size() == N * 256, "selector dimensions");
        embeddings = model.embed->host;
        table = a.get<Byte>(2 * embedBytes);
        upload(table + embedBytes, embeddings + 248077 * embedBytes, embedBytes);
        auto &lm = model.a.tensors.at("output.weight");
        require(lm.type == outputType && lm.bytes == N * headBytes, "head type");
        // Up to one quarter of draft rows can come from this request's
        // prompt. Fill all other slots in vocabulary order. The vocabulary
        // used by the verifier and the original embedding table never change.
        vector<int> ids;
        if (codePieces) {
            require(prompt && codePieces->size() == N, "code vocabulary needs prompt and tokenizer");
            ids = codeRows(*codePieces, *prompt, vocab, source);
            fprintf(stderr, "code_rows=%d\n", vocab);
        } else if (prompt) {
            vector<int> counts(N), chosen;
            for (int id : *prompt) {
                require(id >= 0 && id < N, "prompt token range");
                if (++counts[id] == 1 && id >= 3 * vocab / 4)
                    chosen.push_back(id);
            }
            std::sort(chosen.begin(), chosen.end(),
                      [&](int x, int y) { return counts[x] != counts[y] ? counts[x] > counts[y] : x < y; });
            if (chosen.size() > size_t(vocab / 4))
                chosen.resize(vocab / 4);
            vector<bool> take(N, false);
            for (int id : chosen)
                take[id] = true;
            int need = vocab - int(chosen.size());
            for (int id = 0; id < N; id++) {
                if (take[id])
                    ids.push_back(id);
                else if (need) {
                    ids.push_back(id);
                    --need;
                }
            }
        }
        if (prompt) {
            require(int(ids.size()) == vocab, "draft vocabulary size");
            vocabIds = a.get<int>(vocab);
            upload(vocabIds, ids.data(), vocab * 4);
            fprintf(stderr, "prompt_vocab=%d extra_rows=%d\n", vocab,
                    int(std::count_if(ids.begin(), ids.end(), [&](int i) { return i >= vocab; })));
        }
        projection = shareHead ? nullptr : a.get<bf>(vocab * D);
        feature = a.get<bf>(historyRows * 5 * D);
        // Reuse the empty feature buffer as staging for lossless input
        // decoding. The BF16 head is for proposal only.
        auto stage = reinterpret_cast<Byte *>(feature);
        for (int i = 0; !shareHead && i < vocab; i += 16384) {
            int n = std::min(16384, vocab - i);
            if (!ids.empty() && ids[i + n - 1] != i + n - 1) {
                vector<Byte> rows(headBytes * n);
                for (int j = 0; j < n; ++j)
                    memcpy(rows.data() + headBytes * j, lm.host + size_t(headBytes) * ids[i + j], headBytes);
                upload(stage, rows.data(), rows.size());
            } else
                upload(stage, lm.host + headBytes * i, headBytes * n);
            head<<<n * 8, 256>>>(stage, projection + i * D);
            CHECK(cudaDeviceSynchronize());
        }
        scratch = a.get<bf>(workRows * D);
        x = a.get<float>(workRows * D);
        y = a.get<float>(workRows * D);
        z = a.get<float>(8 * D);
        change = a.get<float>(8 * 512);
        q = a.get<float>(8 * D);
        k = a.get<float>(8 * 256);
        v = a.get<float>(8 * 256);
        g = a.get<float>(8 * 6144);
        u = a.get<float>(8 * 6144);
        pastK = a.get<float>(5 * historyRows * 256);
        pastV = a.get<float>(5 * historyRows * 256);
        logits = a.get<float>(7 * vocab);
        h = a.get<float>(7 * 256);
        list = a.get<MaxPair>(7 * 970 * 16);
        CHECK(cudaDeviceSynchronize());
    }
    ~Probe() {
        for (auto exec : acceptGraphs)
            if (exec)
                cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphExecDestroy(graph);
        cublasDestroy(handle);
        cudaStreamDestroy(stream);
        cudaFreeHost(row);
        cudaFreeHost(request);
        cudaFreeHost(answer);
    }
    bool tileDraft=false, stageDraft=false, joinDraft=false;
    // Called once while the history is still empty. Key/value and fc are
    // shared by large prefill and small accepted-token updates. Leave their
    // layout unchanged so every history update keeps the original GEMM.
    void packTiles() {
        require(!tileDraft && !graph && projection,"pack before use with BF16 proposal head");
        double begin=now();
        size_t bytes=0;
        auto pack=[&](bf *matrix,int rows,int cols) {
            constexpr int chunk=4096;
            require(size_t(chunk)*cols<=size_t(historyRows)*5*D,"draft stage");
            for(int i=0;i<rows;i+=chunk) {
                int size=std::min(chunk,rows-i)*cols;
                CHECK(cudaMemcpyAsync(feature,matrix+i*cols,size*2,cudaMemcpyDeviceToDevice,stream));
                packDraftTiles<<<size/2048,256,0,stream>>>(feature,reinterpret_cast<uint4 *>(matrix+i*cols),cols);
                bytes+=size*2;
            }
        };
        for(int i=0;i<5;i++) {
            string p="layers."+std::to_string(i)+".";
            auto tile=[&](string key,int rows,int cols=D) {
                pack(w(p+key+".weight",rows*cols),rows,cols);
            };
            tile("attention_conv.kernel_projection",512);
            tile("mlp_conv.kernel_projection",512);
            tile("self_attn.q_proj",D); tile("self_attn.o_proj",D);
            tile("mlp.up_proj",6144); tile("mlp.gate_proj",6144);
            tile("mlp.down_proj",D,6144);
        }
        pack(projection,vocab,D);
        CHECK(cudaStreamSynchronize(stream));
        tileDraft=true;
        fprintf(stderr,"draft_tiles=36 bytes=%zu ms=%.5f\n",bytes,1000*(now()-begin));
    }
    void mm(bf *weights, bf *input, F out, int rows, int cols, int b) {
        float one = 1, zero = 0;
        require(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, b, cols, &one, weights, CUDA_R_16BF, cols,
                             input, CUDA_R_16BF, cols, &zero, out, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
                "draft gemm");
    }
    void linear(string name, C input, F out, int rows, int cols = D, int b = 8, bf *stage = nullptr) {
        if (!stage) stage = scratch;
        cast<<<b * cols / 256, 256, 0, stream>>>(input, stage);
        project(name,stage,out,rows,cols,b);
    }
    void project(const string &name, bf *stage, F out, int rows, int cols = D, int b = 8) {
        auto weight=w(name+".weight",rows*cols);
        if(!tileDraft || rows==256) {
            mm(weight,stage,out,rows,cols,b);
            return;
        }
        require(b==8,"draft projection width");
        auto packed=reinterpret_cast<const uint4 *>(weight);
        if(rows==6144)
            draftTile<4,16,8><<<rows/16,128,0,stream>>>(packed,stage,out,rows,cols);
        else if(cols==6144 || rows==512)
            draftTile<16,8,8><<<rows/16,512,0,stream>>>(packed,stage,out,rows,cols);
        else
            draftTile<8,16,8><<<rows/16,256,0,stream>>>(packed,stage,out,rows,cols);
    }
    void norm(string name, C input, F out, int b = 8, int width = D) {
        rms<<<b, 256, 0, stream>>>(input, w(name + ".weight", width), out, width);
    }
    void key(string name, F input, F keys, F values, int b, int position, const int2 *args = nullptr,
             bf *stage = nullptr) {
        // Fresh history uses the bulk workspace with no request parameters.
        // Only accepted rows and live queries have an existing staged input.
        if (stageDraft && args) {
            require(!stage && b <= 8, "draft key scratch");
            project(name + "k_proj", scratch, keys, 256, D, b);
            project(name + "v_proj", scratch, values, 256, D, b);
            if (joinDraft)
                joinedRotate<false><<<b*2,128,0,stream>>>(keys,w(name+"k_norm.weight",128),position,2,args,
                                                          nullptr,nullptr,nullptr);
            else
                normRotate<<<b * 2, 256, 0, stream>>>(keys, w(name + "k_norm.weight",128), position,2,args);
            return;
        }
        linear(name + "k_proj", input, keys, 256, D, b, stage);
        linear(name + "v_proj", input, values, 256, D, b, stage);
        norm(name + "k_norm", keys, keys, b * 2, 128);
        rotate<<<b * 2, 64, 0, stream>>>(keys, position, 2, args);
    }
    void history(int seed, int length) {
        int b = 2048 + length;
        require(b <= L, "length");
        vector<bf> rows(size_t(b) * 5 * D);
        std::ifstream prefix(root + "/tap-0", std::ios::binary);
        prefix.read((char *)rows.data(), 2048 * D * 10);
        std::ifstream tail(root + "/tap-" + std::to_string(seed), std::ios::binary);
        if (!seed)
            tail.seekg(2048 * D * 10);
        tail.read((char *)(rows.data() + 2048 * 5 * D), length * D * 10);
        require(prefix.good() && tail.good(), "tap length");
        upload(feature, rows.data(), rows.size() * 2);
        materialize(0, b);
    }
    // Project only committed feature columns. Rejected columns in feature
    // are scratch. The attention mask stops strictly before the anchor.
    void recordAccepted(int b) {
        stageAccepted<<<b * 5 * D / (8 * 256), 256, 0, stream>>>(feature, scratch, params);
        mm(w("fc.weight", 5 * D * D), scratch, x, D, 5 * D, b);
        if (joinDraft)
            joinedRms<false><<<b,256,0,stream>>>(x,nullptr,nullptr,nullptr,w("hidden_norm.weight",D),y,scratch);
        else if (stageDraft)
            stagedRms<<<b,256,0,stream>>>(x,w("hidden_norm.weight",D),y,scratch);
        else
            norm("hidden_norm", x, y, b);
        for (int l = 0; l < 5; l++) {
            if (joinDraft) {
                string att = "layers." + std::to_string(l) + ".self_attn.";
                project(att+"k_proj",scratch,k,256,D,b);
                project(att+"v_proj",scratch,v,256,D,b);
                joinedRotate<true><<<b*2,128,0,stream>>>(k,w(att+"k_norm.weight",128),prefixLength,2,params,v,
                                                         pastK+l*historyRows*256,pastV+l*historyRows*256);
                continue;
            }
            key("layers." + std::to_string(l) + ".self_attn.", y, k, v, b, prefixLength, params);
            publishAccepted<<<b, 256, 0, stream>>>(k, v, pastK + l * historyRows * 256,
                                                   pastV + l * historyRows * 256, params);
        }
    }
    void advance(int offset) {
        require(graph && request->y < offset && offset < historyRows - 2048, "draft offset");
        request->y = offset;
        setHistoryOffset<<<1, 1, 0, stream>>>(params, offset);
        CHECK(cudaGetLastError());
    }
    void accepted(int start, int b, bool wait = true) {
        require(graph && start == 2048 + request->y && b >= 1 && b <= 8 && start + b <= historyRows,
                "draft frontier");
        auto &exec = acceptGraphs[b];
        if (!exec) {
            cudaGraph_t g;
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            recordAccepted(b);
            CHECK(cudaStreamEndCapture(stream, &g));
            CHECK(cudaGraphInstantiate(&exec, g, 0));
            CHECK(cudaGraphDestroy(g));
        }
        CHECK(submission::launch(exec, stream, submission::Publish));
        // The next draft is on this same stream. The preceding request
        // already uploaded params and finished before the CPU sampled it.
        if (wait)
            CHECK(cudaStreamSynchronize(stream));
    }
    void materialize(int start, int b) {
        require(start >= 0 && b > 0 && b <= L && start + b <= historyRows, "draft context range");
        F ctxX = x, ctxY = y;
        bf *stage = scratch;
        if (b > workRows) {
            require(bulkWorkspace, "missing draft workspace");
            ctxX = reinterpret_cast<F>(bulkWorkspace);
            ctxY = ctxX + L * D;
            stage = reinterpret_cast<bf *>(ctxY + L * D);
        }
        mm(w("fc.weight", 5 * D * D), feature + start * 5 * D, ctxX, D, 5 * D, b);
        norm("hidden_norm", ctxX, ctxY, b);
        for (int l = 0; l < 5; l++)
            key("layers." + std::to_string(l) + ".self_attn.", ctxY, pastK + (l * historyRows + start) * 256,
                pastV + (l * historyRows + start) * 256, b, prefixLength - 2048 + start, nullptr, stage);
        CHECK(cudaStreamSynchronize(stream));
    }
    void launch(bool compact) {
        CHECK(cudaMemcpyAsync(params, request, sizeof(int2), cudaMemcpyHostToDevice, stream));
        CHECK(cudaMemcpyAsync(table, row, embedBytes, cudaMemcpyHostToDevice, stream));
        embed<<<64, 256, 0, stream>>>(table, x);
        const bf *prior = nullptr;
        for (int l = 0; l < 5; l++) {
            string base = "layers." + std::to_string(l) + ".", att = base + "self_attn.";
            for (int part = 0; part < 2; part++) {
                string name = base + (part ? "mlp_conv." : "attention_conv.");
                string scale = base + (part ? "post_attention_layernorm" : "input_layernorm");
                bf *kernel = w(name + "base_kernel", 8192);
                if (stageDraft) {
                    auto weights = w(scale+".weight",D);
                    if (joinDraft && prior)
                        joinedRms<true><<<8,256,0,stream>>>(x,y,change,prior,weights,z,scratch);
                    else if (joinDraft)
                        joinedRms<false><<<8,256,0,stream>>>(x,nullptr,nullptr,nullptr,weights,z,scratch);
                    else
                        stagedRms<<<8,256,0,stream>>>(x,weights,y,scratch);
                    project(name+"kernel_projection",scratch,change,512);
                    stagedConv<<<64,256,0,stream>>>(joinDraft ? z : y,change,kernel,scratch);
                } else {
                    norm(scale,x,y);
                    linear(name + "kernel_projection", y, change, 512);
                    conv<<<64, 256, 0, stream>>>(y, change, kernel, z, 0);
                }
                if (!part) {
                    if (stageDraft) {
                        project(att+"q_proj",scratch,q,D);
                        if (joinDraft)
                            joinedRotate<false><<<128,128,0,stream>>>(q,w(att+"q_norm.weight",128),prefixLength,
                                                                      16,params,nullptr,nullptr,nullptr);
                        else
                            normRotate<<<128,256,0,stream>>>(q,w(att+"q_norm.weight",128),prefixLength,16,params);
                    } else {
                        linear(att + "q_proj", z, q, D);
                        norm(att + "q_norm", q, q, 128, 128);
                        rotate<<<128, 64, 0, stream>>>(q, prefixLength, 16, params);
                    }
                    key(att, z, k, v, 8, prefixLength, params);
                    if (tensorWindow) {
                        windowDots<4,16><<<dim3(33,16),128,0,stream>>>(
                            q,k,pastK+l*historyRows*256,attentionScratch,params);
                        runWindowValues<16,8,1>(stream,attentionScratch,v,
                                                pastV+l*historyRows*256,nullptr,z,params);
                    } else if (splitAttention) {
                        if (groupedScores)
                            groupDots<8, 4><<<dim3(64, 16), 128, 0, stream>>>(
                                q, k, pastK + l * historyRows * 256, attentionScratch, params);
                        else
                            dotScores<<<dim3(16, 128), 256, 0, stream>>>(q, k, pastK + l * historyRows * 256,
                                                                         attentionScratch, params);
                        gatherValues<<<128, 256, 0, stream>>>(attentionScratch, v,
                                                              pastV + l * historyRows * 256, z, params);
                    } else
                        attention<<<128, 256, 0, stream>>>(q, k, v, pastK + l * historyRows * 256,
                                                           pastV + l * historyRows * 256, z, params);
                    linear(att + "o_proj", z, y, D);
                } else if (stageDraft) {
                    project(base+"mlp.gate_proj",scratch,g,6144);
                    project(base+"mlp.up_proj",scratch,u,6144);
                    stagedGate<<<192,256,0,stream>>>(g,u,scratch);
                    project(base+"mlp.down_proj",scratch,y,D,6144);
                } else {
                    linear(base + "mlp.gate_proj", z, g, 6144);
                    linear(base + "mlp.up_proj", z, u, 6144);
                    gate<<<192, 256, 0, stream>>>(g, u);
                    linear(base + "mlp.down_proj", g, y, D, 6144);
                }
                // y and change remain live until the following RMS. The
                // last convolution still updates position zero as normal.
                if (joinDraft && !(l == 4 && part))
                    prior = kernel;
                else
                    conv<<<64, 256, 0, stream>>>(y, change, kernel, x, 1);
            }
        }
        if (stageDraft) {
            if (joinDraft)
                joinedRms<false><<<7,256,0,stream>>>(x+D,nullptr,nullptr,nullptr,w("norm.weight",D),y,scratch);
            else
                stagedRms<<<7,256,0,stream>>>(x+D,w("norm.weight",D),y,scratch);
            project("candidate_selector.hidden_projection",scratch,h,256,D,7);
        } else {
            norm("norm", x + D, y, 7);
            linear("candidate_selector.hidden_projection", y, h, 256, D, 7);
        }
        if(tileDraft) {
            draftTile<2,4,7><<<vocab/16,64,0,stream>>>(reinterpret_cast<const uint4 *>(projection),scratch,logits,vocab,D);
        } else if (projection) {
            mm(projection, scratch, logits, vocab, D, 7);
        } else {
            // Attention has finished. Reuse the query buffer for seven
            // packed hidden vectors. The full target matrix stays read-only.
            require(packedProjection, "unbound shared proposal projection");
            packInputs<<<dim3(4,7),128,0,stream>>>(y, reinterpret_cast<float4 *>(q), D, D);
            packedHead<1,7,true,true><<<vocab / 4,128,0,stream>>>(packedProjection,q,logits,vocabIds);
        }
        shortlist<<<dim3(vocab / 256, 7), 256, 0, stream>>>(logits, list, vocabIds);
        if (compact) {
            mergeRuns<<<7, 1024, 0, stream>>>(list, reduced, vocab / 256);
            CHECK(cudaMemcpyAsync(answer->top, reduced, sizeof(answer->top), cudaMemcpyDeviceToHost, stream));
        }
        CHECK(cudaMemcpyAsync(answer->hidden, h, sizeof(answer->hidden), cudaMemcpyDeviceToHost, stream));
    }
    void captureDraft() {
        require(!graph, "draft already captured");
        CHECK(cudaStreamSynchronize(stream));
        cudaGraph_t captured;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(true);
        CHECK(cudaStreamEndCapture(stream, &captured));
        CHECK(cudaGraphInstantiate(&graph, captured, 0));
        CHECK(cudaGraphDestroy(captured));
    }
    // Run only the existing uncaptured cuBLAS warmup. Use a prompt token at
    // offset zero. The first actual draft overwrites row, request and answer.
    void warmDraft(int token) {
        require(token >= 0 && token < N && projection, "dedicated draft warmup");
        memcpy(row, embeddings + embedBytes * token, embedBytes);
        *request = make_int2(token, 0);
        launch(true);
    }
    vector<int> next(int anchor, int offset, std::mt19937 *copy = nullptr, double temp = 1, int mode = 0) {
        require(anchor >= 0 && anchor < N && offset >= 0 && offset < historyRows - 2048, "draft position");
        memcpy(row, embeddings + embedBytes * anchor, embedBytes);
        *request = make_int2(anchor, offset);
        if (mode == 2) {
            if (!graph) {
                launch(true);
                captureDraft();
            }
            CHECK(submission::launch(graph, stream, submission::Draft));
        } else
            launch(mode == 1);
        CHECK(cudaStreamSynchronize(stream));
        int stride = vocab / 256 * 16;
        vector<MaxPair> choices;
        if (mode == 0) {
            choices.resize(7 * stride);
            CHECK(cudaMemcpy(choices.data(), list, choices.size() * sizeof(MaxPair), cudaMemcpyDeviceToHost));
        }
        auto hidden = answer->hidden;
        vector<int> proposed;
        int prev = anchor;
        for (int t = 0; t < 7; t++) {
            auto p = mode ? answer->top + t * 16 : choices.data() + t * stride;
            if (!mode)
                std::partial_sort(p, p + 16, p + stride, [](MaxPair a, MaxPair b) {
                    return a.value == b.value ? a.id < b.id : a.value > b.value;
                });
            if (!mode)
                std::copy_n(p, 16, answer->top + 16 * t);
            float best = -INFINITY;
            int id = -1;
            MaxPair rescored[16];
            float scores[16] = {};
#if defined(__SSE2__) || defined(_M_X64)
            if (laneSelector)
                selector::scores(pred.data() + prev * 256, succ.data(), hidden + t * 256, p, scores);
#else
            require(!laneSelector, "lane selector requires SSE2");
#endif
            for (int j = 0; j < 16; j++) {
                float score = scores[j];
                if (!laneSelector || checkSelector) {
                    score = p[j].value;
                    for (int r = 0; r < 256; r++)
                        score += __bfloat162float(pred[prev * 256 + r]) * hidden[t * 256 + r] *
                                 __bfloat162float(succ[p[j].id * 256 + r]);
                    if (checkSelector) {
                        require(!memcmp(&score, scores + j, sizeof(score)), "selector score mismatch");
                        ++compared;
                    }
                }
                rescored[j] = {score, p[j].id};
                if (score > best) {
                    best = score;
                    id = p[j].id;
                }
            }
            require(id >= 0 && id < N && std::isfinite(best), "selector score");
            double mass = 0;
            for (auto part : rescored)
                mass += exp(double(part.value - best));
            confidence[t] = 1. / mass;
            if (copy) {
                std::sort(rescored, rescored + 16, [](MaxPair a, MaxPair b) {
                    return a.value == b.value ? a.id < b.id : a.value > b.value;
                });
                double prob[16];
                for (int j = 0; j < 16; j++)
                    prob[j] = exp(double(rescored[j].value - best) / temp);
                double cut = .95 * std::accumulate(prob, prob + 16, 0.);
                int k = 0;
                do {
                    cut -= prob[k++];
                } while (cut > 0 && k < 16);
                id = rescored[std::discrete_distribution<int>(prob, prob + k)(*copy)].id;
            }
            proposed.push_back(id);
            prev = id;
        }
        return proposed;
    }
};
} // namespace proposal
