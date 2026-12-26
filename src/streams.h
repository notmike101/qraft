#pragma once
#include "engine.cuh"
#include "tokenizer.h"
#include <iomanip>
// One independent recurrent history and QSA cache per CUDA stream. Chunked
// prefill is round-robin because the large mapped-expert staging area is shared.
// Decode is submitted for all streams before waiting on any of them.
inline void lowBatch(DeviceModel &model, const Tokenizer &tok, const vector<vector<int>> &prompts, int cap,
                     int chunk, bool graph, int limit, int runs) {
    struct Slot {
        std::unique_ptr<Engine> e;
        vector<int> ids;
        vector<double> stamps;
        bool done = false;
        vector<float> logits = vector<float>(248320);
    };
    int streams = int(prompts.size()), maxLen = 0, totalPrompt = 0;
    for (auto &ids : prompts) {
        require(ids.size() + limit <= size_t(cap), "stream context");
        maxLen = std::max(maxLen, int(ids.size()));
        totalPrompt += int(ids.size());
    }
    vector<Slot> slots(streams);
    for (auto &z : slots)
        z.e = std::make_unique<Engine>(model, cap, chunk, graph);
    for (int r = 0; r < runs; r++) {
        double start = now();
        for (int j = 0; j < streams; j++) {
            auto &z = slots[j];
            z.ids = prompts[j];
            z.e->reset();
            z.done = false;
            z.stamps.clear();
        }
        for (int pos = 0; pos < maxLen; pos += chunk) {
            Range range("prefill chunk");
            for (auto &z : slots) {
                int len = int(z.ids.size());
                if (pos < len)
                    z.e->run(z.ids, pos, std::min(chunk, len - pos), pos + chunk >= len);
            }
        }
        double prefilled = now();
        for (int k = 0; k < limit; k++) {
            Range range("decode batch");
            if (k) {
                bool active = false;
                for (auto &z : slots)
                    if (!z.done) {
                        active = true;
                        z.e->run(z.ids, int(z.ids.size()) - 1, 1, true, false);
                    }
                if (!active)
                    break;
            }
            for (int j = 0; j < streams; j++) {
                auto &z = slots[j];
                if (z.done)
                    continue;
                z.e->sync();
                Range sample("sampling");
                CHECK(cudaMemcpy(z.logits.data(), z.e->logits, 248320 * 4, cudaMemcpyDeviceToHost));
                int id = int(std::max_element(z.logits.begin(), z.logits.end()) - z.logits.begin());
                require(std::isfinite(z.logits[id]), "nonfinite batch logits");
                if (id == 248044 || id == 248046) {
                    z.done = true;
                    continue;
                }
                z.ids.push_back(id);
                std::cout << j << " " << id << " " << tok.piece.at(id) << "\n" << std::flush;
                z.stamps.push_back(now());
            }
        }
        double end = now(), first = end, last = start;
        int total = 0, intervals = 0;
        for (int j = 0; j < streams; j++) {
            auto &z = slots[j];
            if (prompts[j] == prompts[0])
                require(z.ids == slots[0].ids, "replica divergence");
            auto &times = z.stamps;
            total += int(times.size());
            if (!times.empty()) {
                first = std::min(first, times.front());
                last = std::max(last, times.back());
                intervals += int(times.size()) - 1;
            }
            double tps = times.size() > 1 ? (times.size() - 1) / (times.back() - times.front()) : 0;
            fprintf(stderr, "stream=%d run=%d ttft_ms=%.3f gen_tps=%.3f visible=%zu eos=%d\n", j, r,
                    times.empty() ? -1 : 1000 * (times.front() - start), tps, times.size(), z.done);
            std::cerr << "visible_ms" << std::fixed << std::setprecision(5);
            for (double t : times)
                std::cerr << " " << (t - start) * 1000;
            std::cerr << "\n";
        }
        fprintf(stderr, "aggregate=%d run=%d prompt_tps=%.3f gen_tps=%.3f e2e_tps=%.3f visible=%d\n", streams,
                r, totalPrompt / (prefilled - start), intervals ? intervals / (last - first) : 0,
                total / (end - start), total);
    }
}
