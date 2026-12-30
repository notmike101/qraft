#pragma once
#include "engine.cuh"
#include "speculation.h"
__global__ void mtpInput(const Input *tokens, C prev, C current, C en, C hn, F pair) {
    int t = blockIdx.x / 4, g = blockIdx.x % 4;
    C hidden = t ? current + (t - 1) * 8192 : prev;
    float a = 0, b = 0;
    for (int i = threadIdx.x; i < 2048; i += 256) {
        float x = lookup(tokens[t].token, i), h = hidden[g * 2048 + i];
        a += x * x;
        b += h * h;
    }
    float u = rsqrtf(reduce(a) / 2048 + 1e-6f);
    float v = rsqrtf(reduce(b) / 2048 + 1e-6f);
    for (int i = threadIdx.x; i < 2048; i += 256) {
        pair[blockIdx.x * 4096 + i] = lookup(tokens[t].token, i) * u * en[i];
        pair[blockIdx.x * 4096 + 2048 + i] = hidden[g * 2048 + i] * v * hn[g * 2048 + i];
    }
}
struct Draft {
    Engine &e;
    int depth;
    Arena arena;
    Recurrent *save;
    F last, hidden, pair, output;
    int attempts[4] = {}, hits[4] = {}, rounds = 0, replays = 0, commits = 0;
    double draftMs = 0, verifyMs = 0, replayMs = 0;
    static size_t bytes(int chunk, int depth) {
        return sizeof(Recurrent) + size_t(chunk) * 24576 * 4 + 8192 * 4 + (depth + 1) * 248320 * 4 + MiB;
    }
    Draft(Engine &engine, int d) : e(engine), depth(d) {
        require(depth > 0 && depth <= 4 && e.chunk >= depth + 1, "MTP depth or chunk");
        arena.alloc(bytes(e.chunk, d));
        save = arena.get<Recurrent>(1);
        last = arena.get<float>(8192);
        hidden = arena.get<float>(e.chunk * 8192);
        pair = arena.get<float>(e.chunk * 16384);
        output = arena.get<float>((depth + 1) * 248320);
    }
    void copy(void *dst, const void *src, size_t bytes) {
        CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, e.s));
    }
    void predict(const vector<int> &ids, int pos, int b, C prev, C cur, bool head) {
        require(pos > 0 && pos + b <= int(ids.size()), "draft position");
        for (int t = 0; t < b; t++) {
            e.pinned[t].pos = pos + t - 1;
#ifdef QRAFT_DYNAMIC35
            throw std::runtime_error("Dynamic 3.5 MTP unsupported");
#else
            memcpy(e.pinned[t].token, e.model.file.embed->host + 1152ull * ids[pos + t], 1152);
#endif
        }
        CHECK(cudaMemcpyAsync(e.tokens, e.pinned, b * sizeof(Input), cudaMemcpyHostToDevice, e.s));
        const string n = "blk.40.nextn.";
        mtpInput<<<4 * b, 256, 0, e.s>>>(e.tokens, prev, cur, e.get(n + "enorm.weight").fp(),
                                         e.get(n + "hnorm.weight").fp(), pair);
        linear(e.s, e.get(n + "eh_proj.weight"), pair, e.work->res, 4 * b);
        e.layer(40, b);
        if (head) {
            e.hc(n + "hc_head_", 1, true);
            linear(e.s, e.get("output.weight"), e.work->input, output, 1);
        }
        e.sync();
    }
    // Bring the shifted predictor cache to one token behind the target.
    void commit(const vector<int> &ids, int pos, int b) {
        copy(hidden, e.work->res, b * 8192 * 4);
        if (pos == 0) {
            if (b > 1)
                predict(ids, 1, b - 1, hidden, hidden + 8192, false);
        } else
            predict(ids, pos, b, last, hidden, false);
        copy(last, hidden + (b - 1) * 8192, 8192 * 4);
        e.sync();
    }
    void prefill(const vector<int> &ids, int pos, int b, bool head) {
        e.run(ids, pos, b, false);
        if (head) {
            e.hc("output_hc_", b, true);
            linear(e.s, e.get("output.weight"), e.work->input + (b - 1) * 2048, e.logits, 1);
        }
        commit(ids, pos, b);
    }
    template <class Sample> Decision step(vector<int> &ids, int left, Sample sample) {
        int pos = int(ids.size()) - 1, k = std::min(depth, left);
        auto original = ids.size();
        vector<int> drafts;
        double start = now();
        {
            Range range("draft");
            copy(save, e.state, sizeof(Recurrent));
            for (int j = 0; j < k; j++) {
                predict(ids, pos + j, 1, j ? e.work->res : last, nullptr, true);
                int d = sample(output, false);
                drafts.push_back(d);
                ids.push_back(d);
                if (stopToken(d))
                    break;
            }
            copy(e.state->tail[10], save->tail[10], sizeof(save->tail[10]));
        }
        double afterDraft = now();
        Decision result;
        int b = 1 + int(drafts.size());
        {
            Range range("verification");
            e.run(ids, pos, b, false);
            e.hc("output_hc_", b, true);
            linear(e.s, e.get("output.weight"), e.work->input, output, b);
            e.sync();
            result = verify(drafts, left, [&](int i) { return sample(output + 248320 * i, true); });
        }
        double afterVerify = now();
        int keep = 1 + result.accepted;
        ids.resize(original + result.accepted);
        if (keep < b) {
            Range range("rollback");
            copy(e.state, save, sizeof(Recurrent));
            // Keys beyond the committed position are invalid, overwritten before use.
            e.run(ids, pos, keep, false);
            replays++;
        }
        commit(ids, pos, keep);
        ids.resize(original);
        rounds++;
        commits += int(result.emitted.size());
        for (int j = 0; j < b - 1; j++) {
            attempts[j]++;
            hits[j] += j < result.accepted;
        }
        draftMs += (afterDraft - start) * 1000;
        verifyMs += (afterVerify - afterDraft) * 1000;
        replayMs += (now() - afterVerify) * 1000;
        return result;
    }
    void report() {
        fprintf(stderr,
                "mtp rounds=%d committed=%d replay=%d draft_ms=%.3f verify_ms=%.3f restore_sync_ms=%.3f",
                rounds, commits, replays, draftMs, verifyMs, replayMs);
        for (int j = 0; j < depth; j++)
            fprintf(stderr, " depth%d=%d/%d", j + 1, hits[j], attempts[j]);
        fprintf(stderr, "\n");
        std::fill_n(attempts, 4, 0);
        std::fill_n(hits, 4, 0);
        rounds = replays = commits = 0;
        draftMs = verifyMs = replayMs = 0;
    }
};
