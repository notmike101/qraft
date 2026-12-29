#pragma once

// Private replay records. The second half of each 9216-word output row is
// scratch for other operations. Never serialize it or raw device pointers.
namespace gate_sample {
constexpr int sharedBytes = 512 * (2048 + 128);
struct Row {
    float x[2048], y[4608];
    int ids[8], peer[8];
};

#ifdef QRAFT_CAPTURE_GATE
struct Probe {
    Arena buffer;
    Row *data = nullptr;
    Bank banks[40]{};
    B gate[40]{}, up[40]{};
    bool saved[4][2]{};

    void init() {
        buffer.alloc(80 * sizeof(Row) + 256);
        data = buffer.get<Row>(80);
    }
    void stage(int l, cudaStream_t s, Bank bank, B g, B u, C x, C y, const int *ids, const int *peer, int w) {
        require(l >= 0 && l < 40 && data && w == (peer ? 2 : 1), "invalid gate capture");
        banks[l] = bank;
        gate[l] = g;
        up[l] = u;
        for (int t=0; t<w; t++) {
            Row *r = data + 2*l + t;
            auto copy = [&](void *dst, const void *src, size_t n) {
                CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s));
            };
            copy(r->x, x + 2048*t, sizeof(r->x));
            copy(r->y, y + 9216*t, sizeof(r->y));
            copy(r->ids, ids + 8*t, sizeof(r->ids));
            if (peer) copy(r->peer, peer + 8*t, sizeof(r->peer));
            else CHECK(cudaMemsetAsync(r->peer, 255, sizeof(r->peer), s));
        }
    }
    void sample(cudaStream_t stream, int turn, int step, int w) {
        require(turn>=0 && turn<4 && w>0, "need a four-turn review");
        if (step<100 || w>2 || saved[turn][w-1]) return;
        CHECK(cudaStreamSynchronize(stream));
        // No other round can evict a slot until we return to the verifier.
        vector<Row> rows(80);
        CHECK(cudaMemcpy(rows.data(), data, 80*sizeof(Row), cudaMemcpyDeviceToHost));
        string path = "results/gates170/" + std::to_string(turn) + "-" + std::to_string(w) + ".bin";
        require(!std::ifstream(path).good(), "gate capture exists");
        std::ofstream out(path, std::ios::binary);
        vector<Byte> bytes(sharedBytes);
        auto write = [&](const void *p, size_t n) { out.write(reinterpret_cast<const char *>(p), n); };
        auto dump = [&](B src, int n) {
            require(n>0 && n<=sharedBytes, "gate plane size");
            CHECK(cudaMemcpy(bytes.data(), src, n, cudaMemcpyDeviceToHost));
            write(bytes.data(), n);
        };
        write(&step, sizeof(step));
        for (int l=0; l<40; l++) {
            auto bank = banks[l];
            Row *p = rows.data() + 2*l;
            require(bank.base && bank.slots>0 && bank.slots<=256, "missing bank");
            write(&bank.gate, sizeof(int));
            write(&bank.slots, sizeof(int));
            write(p, w*sizeof(Row));
            dump(gate[l], sharedBytes);
            dump(up[l], sharedBytes);
            bool seen[256]{};
            for (int j=0; j<w*8; j++) {
                int id = p[j/8].ids[j%8];
                require(id>=0 && id<bank.slots, "invalid captured slot");
                if (seen[id]) continue;
                seen[id] = true;
                B plane = bank.base + size_t(id)*bank.gate;
                dump(plane, bank.gate);
                dump(plane + bank.offset(1, bank.slots), bank.gate);
            }
        }
        out.close();
        require(out.good(), "write gate capture");
        saved[turn][w-1] = true;
    }
};
#endif
}
