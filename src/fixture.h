#pragma once
#include "checkpoint.h"
#include <filesystem>
// Test-only full-prefix fixture. Never read raw device pointers or dimensions
// from the file. Transfer only the live prefix and the prompt routing counts.
inline void fixture(Checkpoint &cp, const vector<int> &prompt, const string &file, bool load) {
    Engine &e = cp.e;
    e.sync();
    require(load || !std::filesystem::exists(file), "refusing to replace an existing fixture");
    std::fstream f(file, std::ios::binary | (load ? std::ios::in : std::ios::out));
    require(f.good(), "fixture open");
    uint64_t hash = 14695981039346656037ull;
    auto stream = [&](void *p, size_t bytes) {
        char *data = (char *)p;
        if (load)
            f.read(data, bytes);
        else
            f.write(data, bytes);
        require(f.good(), "short fixture");
        for (size_t i = 0; i < bytes; i++)
            hash = (hash ^ (unsigned char)data[i]) * 1099511628211ull;
    };
    vector<int> ids = prompt;
    int header[] = {0x51464b56, 1, int(ids.size()), int(sizeof(Recurrent))};
    stream(header, sizeof(header));
    require(header[0] == 0x51464b56 && header[1] == 1 && header[2] == int(ids.size()) &&
                header[3] == int(sizeof(Recurrent)),
            "fixture format");
    stream(ids.data(), ids.size() * 4);
    require(ids == prompt, "fixture prompt mismatch");
    vector<Byte> buf(8 * MiB);
    auto copy = [&](void *ptr, size_t bytes) {
        for (size_t offset = 0; offset < bytes; offset += buf.size()) {
            size_t n = std::min(buf.size(), bytes - offset);
            Byte *p = (Byte *)ptr + offset;
            if (!load)
                CHECK(cudaMemcpy(buf.data(), p, n, cudaMemcpyDeviceToHost));
            stream(buf.data(), n);
            if (load)
                CHECK(cudaMemcpy(p, buf.data(), n, cudaMemcpyHostToDevice));
        }
    };
    copy(cp.state, sizeof(Recurrent));
    copy(cp.logits, 248320 * 4);
    for (int l = 0; l < 10; l++) {
        copy(e.cache[l].kv, ids.size() * 2048);
        copy(e.cache[l].index, (ids.size() / 4) * 256);
    }
    for (int l = 0; l < 40; l++) {
        int histogram[256]{};
        if (!load)
            CHECK(cudaMemcpy(histogram, e.model.directory[l].histogram, sizeof(histogram),
                             cudaMemcpyDeviceToHost));
        stream(histogram, sizeof(histogram));
        if (load && e.bankMode)
            CHECK(cudaMemcpy(e.model.directory[l].histogram, histogram, sizeof(histogram),
                             cudaMemcpyHostToDevice));
    }
    if (load) {
        uint64_t expected = 0;
        f.read((char *)&expected, sizeof(expected));
        require(f.good() && hash == expected && f.peek() == EOF, "corrupt fixture");
        cp.prefix = prompt;
    } else {
        f.write((const char *)&hash, sizeof(hash));
        f.flush();
        require(f.good(), "fixture write");
    }
    fprintf(stderr, "diagnostic_fixture=%s tokens=%zu checksum=%llu\n", load ? "read" : "write", ids.size(),
            (unsigned long long)hash);
}
