#pragma once
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>
using std::string;
using std::vector;
using Byte = unsigned char;
inline void require(bool ok, const string &why) {
    if (!ok)
        throw std::runtime_error(why);
}
struct Mapping {
    const Byte *p;
    size_t size;
    explicit Mapping(const string &path) {
        HANDLE file =
            CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        require(file != INVALID_HANDLE_VALUE, "open " + path);
        LARGE_INTEGER n{};
        GetFileSizeEx(file, &n);
        size = n.QuadPart;
        HANDLE obj = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(file);
        require(obj != nullptr, "map " + path);
        p = (const Byte *)MapViewOfFile(obj, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(obj);
        require(p != nullptr, "view " + path);
    }
    Mapping(const Mapping &) = delete;
    ~Mapping() { UnmapViewOfFile(p); }
};
enum Type { F32 = 0, F16 = 1, Q51 = 7, Q8 = 8, Q4K = 12, Q5K = 13, Q6K = 14, IQ4 = 20, IQ4XS = 23, BF = 30 };
inline size_t rowBytes(int t, int n) {
    switch (t) {
    case F32:
        return 4ull * n;
    case BF:
    case F16:
        return 2ull * n;
    case Q8:
    case Q51:
    case IQ4:
        require(n % 32 == 0, "block width");
        return n / 32 * (t == Q8 ? 34 : t == Q51 ? 24 : 18);
#if defined(QRAFT_REFERENCE_IQ4_XS) || defined(QRAFT_DYNAMIC5S)
    case IQ4XS:
        require(n % 256 == 0, "IQ4_XS block width");
        return size_t(n / 256) * 136;
#endif
    case Q4K:
    case Q5K:
    case Q6K:
        require(n % 256 == 0, "K width");
        return n / 256 * (t == Q4K ? 144 : t == Q5K ? 176 : 210);
    default:
        throw std::runtime_error("unsupported type " + std::to_string(t));
    }
}
struct Tensor {
    int cols = 1, rows = 1, planes = 1, type = 0;
    size_t offset = 0, bytes = 0;
    const Byte *host = nullptr, *gpu = nullptr;
    const float *fp() const {
        require(type == F32 && gpu, "expected F32");
        return (const float *)gpu;
    }
};
struct GGUF : Mapping {
    size_t pos = 0;
    std::unordered_map<string, Tensor> tensors;
    std::unordered_map<string, vector<uint64_t>> meta;
    vector<string> tokens, merges;
    const Byte *take(size_t n) {
        require(n <= size - pos, "truncated GGUF");
        pos += n;
        return p + pos - n;
    }
    template <class T> T get() {
        T v;
        memcpy(&v, take(sizeof(v)), sizeof(v));
        return v;
    }
    string str() {
        auto n = get<uint64_t>();
        return string((const char *)take(n), n);
    }
    uint64_t number(unsigned kind) {
        static const unsigned width[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        require(kind < 13 && width[kind], "bad metadata kind");
        uint64_t v = 0;
        memcpy(&v, take(width[kind]), width[kind]);
        return v;
    }
    explicit GGUF(const string &path) : Mapping(path) {
        require(get<unsigned>() == 0x46554747 && get<unsigned>() == 3, "GGUF v3 required");
        auto nt = get<uint64_t>(), nk = get<uint64_t>();
        require(nt <= 10000 && nk <= 10000, "GGUF counts");
        while (nk--) {
            string name = str();
            unsigned k = get<unsigned>();
            uint64_t n = 1;
            if (k == 9) {
                k = get<unsigned>();
                n = get<uint64_t>();
            }
            require(n <= 1000000, "array size");
            auto &v = meta[name];
            while (n--) {
                if (k == 8) {
                    auto s = str();
                    if (name == "tokenizer.ggml.tokens")
                        tokens.push_back(std::move(s));
                    if (name == "tokenizer.ggml.merges")
                        merges.push_back(std::move(s));
                    if (name == "general.architecture")
                        require(s == "qwen4exp", "architecture");
                } else
                    v.push_back(number(k));
            }
        }
        while (nt--) {
            string name = str();
            unsigned d = get<unsigned>();
            require(d >= 1 && d <= 3, "tensor rank");
            Tensor t;
            for (unsigned j = 0; j < d; j++) {
                auto dim = get<uint64_t>();
                require(dim && dim <= 160003584, "tensor extent");
                (j == 0 ? t.cols : j == 1 ? t.rows : t.planes) = int(dim);
            }
            t.type = get<unsigned>();
            t.offset = get<uint64_t>();
            size_t rb = rowBytes(t.type, t.cols);
            require(rb <= size / t.rows / t.planes, "invalid byte count");
            t.bytes = rb * t.rows * t.planes;
            require(tensors.emplace(name, t).second, "duplicate tensor");
        }
        size_t base = (pos + 31) & ~size_t(31);
        vector<std::pair<size_t, size_t>> areas;
        for (auto &kv : tensors) {
            Tensor &t = kv.second;
            require(base <= size && t.offset % 32 == 0 && t.offset <= size - base &&
                        t.bytes <= size - base - t.offset,
                    "bad offset");
            t.offset += base;
            t.host = p + t.offset;
            areas.emplace_back(t.offset, t.offset + t.bytes);
        }
        std::sort(areas.begin(), areas.end());
        for (size_t i = 1; i < areas.size(); ++i)
            require(areas[i - 1].second <= areas[i].first, "overlap");
    }
    void split(int i) {
        require(meta.at("split.no").at(0) == i && meta.at("split.count").at(0) == 2 &&
                    meta.at("split.tensors.count").at(0) == 912 && tensors.size() == (i ? 1 : 911),
                "wrong shard");
    }
};
#ifdef QRAFT_DYNAMIC5
constexpr int pleType = Q51, pleRowBytes = 96, nextType = Q6K;
constexpr char shardStem[] = "/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-";
#else
constexpr int pleType = IQ4, pleRowBytes = 72, nextType = Q5K;
constexpr char shardStem[] = "/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-";
#endif
#ifdef QRAFT_DYNAMIC5S
constexpr int embedType = Q8, outputType = Q8, embedBytes = 2176, headBytes = 2176;
#elif defined(QRAFT_DYNAMIC5M)
constexpr int embedType = Q5K, outputType = Q8, embedBytes = 1408, headBytes = 2176;
#elif defined(QRAFT_DYNAMIC5)
constexpr int embedType = Q6K, outputType = Q8, embedBytes = 1680, headBytes = 2176;
#elif defined(QRAFT_DYNAMIC35)
constexpr int embedType = Q8, outputType = Q8, embedBytes = 2176, headBytes = 2176;
#else
constexpr int embedType = IQ4, outputType = Q6K, embedBytes = 1152, headBytes = 1680;
#endif
struct Weights {
    GGUF a, b;
    Tensor *embed, *table;
    uint64_t mult[3], start[16], mod[16];
    explicit Weights(const string &root)
#ifdef QRAFT_DYNAMIC5S
        : a(root + "/UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00001-of-00002.gguf"),
#elif defined(QRAFT_DYNAMIC5M)
        // The two variants share the identical second shard (see fetch236).
        : a(root + "/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf"),
#else
        : a(root + shardStem + "00001-of-00002.gguf"),
#endif
          b(root + shardStem + "00002-of-00002.gguf") {
        a.split(0);
        b.split(1);
        validate();
        embed = &a.tensors.at("token_embd.weight");
        table = &b.tensors.at("per_layer_token_embd.weight");
        require(embed->type == embedType && embed->cols == 2048 && embed->rows == 248320 && table->type == pleType &&
                    table->cols == 128 && table->rows == 160003584,
                "embedding");
        for (int i = 0; i < 16; i++) {
            if (i < 3)
                mult[i] = a.meta.at("qwen4exp.ple.layer_multipliers").at(i);
            start[i] = a.meta.at("qwen4exp.ple.head_offsets").at(i);
            mod[i] = a.meta.at("qwen4exp.ple.head_vocab_sizes").at(i);
            require(mod[i] && start[i] < table->rows && mod[i] <= table->rows - start[i], "hash bounds");
        }
    }
    void validate() {
        auto check = [&](const string &n, int cols, int rows, int planes, int type) {
            auto it = a.tensors.find(n);
            require(it != a.tensors.end(), "missing tensor " + n);
            auto &t = it->second;
            require(t.cols == cols && t.rows == rows && t.planes == planes &&
                        (type < 0 ? (t.type == Q4K || t.type == Q5K || t.type == Q6K) : t.type == type),
                    "layout " + n);
        };
        auto field = [&](const string &k, uint64_t wanted) {
            require(a.meta.at("qwen4exp." + k).at(0) == wanted, "metadata " + k);
        };
        field("block_count", 41);
        field("nextn_predict_layers", 1);
        field("embedding_length", 2048);
        field("attention.indexer.top_k", 2048);
        field("ple.eos_token_id", 248044);
        field("ple.layers", 1);
        field("expert_count", 256);
        field("expert_used_count", 8);
        field("rope.dimension_count", 64);
        check("token_embd.weight", 2048, 248320, 1, embedType);
        check("output.weight", 2048, 248320, 1, outputType);
        for (int l = 0; l < 41; l++) {
            auto n = "blk." + std::to_string(l) + ".";
            int t = l == 40 ? nextType : Q8;
            auto matrix = [&](string key, int cols, int rows, int type) {
                check(n + key + ".weight", cols, rows, 1, type);
            };
            auto vec = [&](string key, int width) { matrix(key, width, 1, F32); };
            for (string key : {"hc_attn_", "hc_ffn_"}) {
                vec(key + "norm", 8192);
                matrix(key + "down_inject", 8192, 260, t);
                matrix(key + "up", 256, 8192, t);
            }
            vec("ffn_gate_inp_shexp", 2048);
            matrix("ffn_gate_inp", 2048, 256, F32);
            for (string key : {"gate", "down", "up"}) {
                int x = key == "down" ? 512 : 2048, y = key == "down" ? 2048 : 512;
#ifdef QRAFT_DYNAMIC5S
                const int expert = key == "down" ? (l < 8 ? Q5K : Q6K) :
                                   l < 8 ? IQ4XS : l < 16 ? Q4K : l < 40 ? Q5K : Q6K;
#elif defined(QRAFT_DYNAMIC5M)
                const int expert = key == "down" || l == 40 ? Q6K : Q5K;
#elif defined(QRAFT_DYNAMIC5)
                const int expert = (key == "down" || l >= 32) ? Q6K : Q5K;
#else
                const int expert = l == 40 ? nextType : -1;
#endif
                check(n + "ffn_" + key + "_exps.weight", x, y, 256, expert);
                matrix("ffn_" + key + "_shexp", x, y, t);
            }
            if (l == 1) {
                matrix("ple_conv1d", 4, 8192, F16);
                matrix("ple_key", 2048, 8192, BF);
                matrix("ple_value", 2048, 2048, BF);
                for (string k : {"key", "query", "conv"})
                    vec("ple_norm_" + k, 8192);
            }
            if (l % 4 == 3 || l == 40) {
                vec("attn_k_norm", 256);
                vec("attn_q_norm", 256);
                matrix("attn_q", 2048, 8192, t);
                matrix("attn_k", 2048, 512, t);
                matrix("attn_v", 2048, 512, t);
                matrix("attn_output", 4096, 2048, t);
                vec("indexer.k_norm", 128);
                vec("indexer.q_norm", 128);
                matrix("indexer.k_proj", 2048, 128, BF);
                matrix("indexer.q_proj", 2048, 512, BF);
            } else {
                check(n + "ssm_a", 32, 1, 1, F32);
                check(n + "ssm_dt.bias", 32, 1, 1, F32);
                vec("ssm_norm", 128);
                matrix("ssm_conv1d", 4, 8192, F32);
                matrix("ssm_beta_alpha", 2048, 64, Q8);
#ifdef QRAFT_DYNAMIC5M
                matrix("attn_qkv_gate", 2048, 12288, Q6K);
#else
                matrix("attn_qkv_gate", 2048, 12288, Q8);
#endif
                matrix("ssm_out", 4096, 2048, Q8);
            }
        }
        for (string prefix : {"output_hc_", "blk.40.nextn.hc_head_"}) {
            int t = prefix == "output_hc_" ? Q8 : nextType;
            check(prefix + "norm.weight", 8192, 1, 1, F32);
            check(prefix + "down.weight", 8192, 256, 1, t);
            check(prefix + "up.weight", 256, 8192, 1, t);
        }
        check("blk.40.nextn.eh_proj.weight", 4096, 2048, 1, nextType);
        check("blk.40.nextn.enorm.weight", 2048, 1, 1, F32);
        check("blk.40.nextn.hnorm.weight", 8192, 1, 1, F32);
    }
    void substituteDraft(const GGUF &mtp) {
        int count = 0;
        for (auto &[name, t] : a.tensors) {
            if (name.find("blk.40.") != 0)
                continue;
            const auto &q = mtp.tensors.at(name);
            require(t.cols == q.cols && t.rows == q.rows && t.planes == q.planes, "draft shape " + name);
            require((t.type == Q5K && q.type == Q8) ||
                        (q.type == t.type && memcmp(t.host, q.host, t.bytes) == 0),
                    "draft mismatch " + name);
            t = q;
            count++;
        }
        require(count == 30 && mtp.tensors.size() == 32, "draft map");
    }
    std::array<int, 16> hash(int tok, int prev = 248044, int older = 248044) const {
        uint64_t h = mult[0] * tok ^ mult[1] * prev;
        std::array<int, 16> ids;
        for (int i = 0; i < 16; i++) {
            if (i == 8)
                h ^= mult[2] * (prev == 248044 ? 248044 : older);
            ids[i] = int(start[i] + h % mod[i]);
        }
        return ids;
    }
};
