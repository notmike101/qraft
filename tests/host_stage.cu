// Time the real loader in a fresh process. Validate the packed host planes
// and read every resident byte back only after the load timer has stopped.
#include "../src/engine.cuh"
#include <cstdio>
#include <cstring>

namespace {
void audit(DeviceModel &model, size_t &host, size_t &device) {
    constexpr size_t tile = 512;
    vector<Byte> reference(176 * tile);
    size_t peak = 0;
    for (const auto &bank : model.banks)
        peak = std::max(peak, size_t(256) * std::max(bank.gate, bank.down));
    vector<Byte> copy(peak);
    for (int layer = 0; layer < 40; ++layer) {
        const auto &bank = model.banks[layer];
        require(bank.backing == model.mapped.data + host, "host order");
        if (layer >= model.hostLayers)
            require(bank.base == model.poolBase + device, "device order");
        for (auto role : {"gate", "up", "down"}) {
            string key = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
            const Tensor &w = model.file.a.tensors.at(key);
            B packed = model.mapped.data + host;
            if (w.type == Q4K || w.type == Q5K) {
                size_t stride = w.type == Q4K ? 144 : 176;
                require(w.bytes % stride == 0, "partial expert blocks");
                for (size_t j = 0; j < w.bytes; j += tile * stride) {
                    size_t bytes = std::min(stride * tile, w.bytes - j);
                    if (w.type == Q4K)
                        packHostBlocks<false>(reference.data(), w.host + j, bytes / stride);
                    else
                        packHostBlocks<true>(reference.data(), w.host + j, bytes / stride);
                    require(!std::memcmp(reference.data(), packed + j, bytes), "packed content");
                }
            } else {
                require(!std::memcmp(w.host, packed, w.bytes), "raw content");
            }
            host += w.bytes;
            if (layer < model.hostLayers) {
                require(w.gpu == packed, "host plane address");
            } else {
                require(w.gpu == model.poolBase + device && w.bytes <= copy.size(), "resident plane address");
                CHECK(cudaMemcpy(copy.data(), w.gpu, w.bytes, cudaMemcpyDeviceToHost));
                require(!std::memcmp(copy.data(), packed, w.bytes), "uploaded content");
                device += w.bytes;
            }
        }
    }
    require(host == model.mapped.used && device == model.poolSize, "all weights checked");
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 4, "usage: host_stage workers host_layers overlap");
    int workers = HostBudget::number(argv[1], 1, 20, "workers");
    int layers = HostBudget::number(argv[2], 1, 16, "layers");
    HostBudget budget;
    budget.overlap = HostBudget::number(argv[3], 0, 1, "overlap") != 0;
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free >= 22000 * MiB, "busy device");
    Weights w("C:/models/Qwen4-35B-A3B");
    HostWorkers team(workers);
    double start = now();
    DeviceModel model(w, 0, layers, false, true, 0, false, false, &team, true, 16, kvfifo::defaultTokens, false,
                      0, false, budget);
    double load = now() - start;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free >= budget.deviceBytes() && model.hostLayers == layers, "device budget");
    size_t host = 0, device = 0;
    audit(model, host, device);
    printf("workers,layers,overlap,load_ms,host_bytes,device_bytes,free_bytes\n");
    printf("%d,%d,%d,%.6f,%zu,%zu,%zu\n", workers, layers, int(budget.overlap), load * 1000, host, device,
           free);
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
