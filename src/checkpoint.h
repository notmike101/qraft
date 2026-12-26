#pragma once
#include "mtp.cuh"
// One branch point per stream. Cache positions below the anchor are immutable
// until eviction. Everything above it is disposable, including pooled index keys.
struct Checkpoint {
    Engine &e;
    Draft *draft;
    Arena store;
    Recurrent *state;
    F hidden, logits;
    vector<int> prefix;
    bool host;
    static constexpr size_t budget = sizeof(Recurrent) + 2 * MiB;
    Checkpoint(Engine &engine, Draft *d, bool cpu) : e(engine), draft(d), host(cpu) {
        store.alloc(budget, cpu);
        state = store.get<Recurrent>(1);
        hidden = store.get<float>(8192);
        logits = store.get<float>(248320);
    }
    void evict() { prefix.clear(); }
    void transfer(bool restore) {
        auto move = [&](void *snapshot, void *live, size_t bytes) {
            auto kind = !host     ? cudaMemcpyDeviceToDevice
                        : restore ? cudaMemcpyHostToDevice
                                  : cudaMemcpyDeviceToHost;
            CHECK(cudaMemcpyAsync(restore ? live : snapshot, restore ? snapshot : live, bytes, kind, e.s));
        };
        if (restore)
            e.alternateState = false; // The complete checkpoint replaces the primary bank.
        else
            e.publishState();
        move(state, e.state, sizeof(Recurrent));
        move(logits, e.logits, 248320 * 4);
        if (draft)
            move(hidden, draft->last, 8192 * 4);
        e.sync();
    }
    void save(const vector<int> &ids, int count) {
        Range range("checkpoint save");
        double start = now();
        require(count > 0 && count <= int(ids.size()), "empty checkpoint");
        prefix.assign(ids.begin(), ids.begin() + count);
        transfer(false);
        report("save", now() - start);
    }
    size_t hit(const vector<int> &ids) const {
        return ids.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), ids.begin())
                   ? prefix.size()
                   : 0;
    }
    int restore(const vector<int> &ids) {
        Range range("checkpoint restore");
        double start = now();
        int n = int(hit(ids));
        if (!n) {
            evict();
            e.reset();
            return 0;
        }
        transfer(true);
        report("restore", now() - start);
        return n;
    }
    void report(const char *op, double elapsed) const {
        size_t bytes = sizeof(Recurrent) + 248320 * 4 + (draft ? 8192 * 4 : 0);
        fprintf(stderr, "checkpoint=%s pos=%zu ms=%.4f pcie=%zu bytes=%zu\n", op, prefix.size(), elapsed * 1000,
                host ? bytes : 0, bytes);
    }
};
