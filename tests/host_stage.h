#pragma once
// Diagnostic exit before inference. Use the same mapped weights, CUDA
// stream, scratch and per-token hashes as the real cold sweep.
inline void checkHostStage(Engine &e, const vector<int> &ids) {
    static_assert(sizeof(Input) == (embedType == Q8 ? 1168 : (embedType == Q6K || embedType == Q5K) ? 1552 : 2308));
    require(e.chunk == 256 && ids.size() == 150000, "150K staging fixture");
    vector<Input> ref(6144), copy(6144);
    auto gpu = reinterpret_cast<Input *>(prefill.staging);
    auto transfer = [&](bool check) {
        double elapsed = 0;
        for (int pos = 0; pos < 149760; pos += 6144) {
            int n = std::min(6144, 149760 - pos);
            auto start = now();
            e.stageSweep(ids, pos, n / 256, 256, gpu);
            e.sync();
            elapsed += now() - start;
            if (check) {
                e.gatherRows(ids, pos, n, ref.data());
                CHECK(cudaMemcpy(copy.data(), gpu, n * sizeof(Input), cudaMemcpyDeviceToHost));
                require(!memcmp(copy.data(), ref.data(), n * sizeof(Input)), "stage differs");
            }
        }
        return 1000 * elapsed;
    };
    auto &model = e.model;
    const size_t n = model.poolSize - model.extraSlotsBytes;
    vector<Byte> buf(32 * MiB);
    for (size_t off = 0; off < n; off += buf.size()) {
        size_t len = std::min(buf.size(), n - off);
        CHECK(cudaMemcpy(buf.data(), model.poolBase + off, len, cudaMemcpyDeviceToHost));
        require(!memcmp(buf.data(), model.banks[model.hostLayers].backing + off, len),
                "resident bank mismatch");
    }
    fprintf(stderr, "resident exact bytes=%zu\n", n);
    for (int nthreads : {0, 1, 4, 8, 10, 20, 20, 10, 8, 4, 1, 0}) {
        std::unique_ptr<HostWorkers> team;
        if (nthreads)
            team = std::make_unique<HostWorkers>(nthreads);
        e.hostWorkers = team.get();
        transfer(true);
        for (int i = 0; i < 3; i++)
            fprintf(stderr, "stage workers=%d exact=149760 ms=%.5f\n", nthreads, transfer(false));
        e.hostWorkers = nullptr;
    }
}
