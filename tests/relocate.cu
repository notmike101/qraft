#include "../src/engine.cuh"
#include <random>
#include <numeric>

// Make the first two layers host-only and arrange the third layer at
// the start of the device allocation. Its reversed expert IDs force cycles.
int main() try {
    size_t free, total;
    CHECK(cudaMemGetInfo(&free, &total));
    require(free > 20ull * 1024 * MiB, "GPU busy");
    constexpr int slots = 244, layers = 40, hostLayers = 2;
    constexpr size_t plane = 256ull * pageBytes, size = plane * 3 * layers, used = slots * size / 256;
    Arena host, gpu, work;
    host.alloc(size, true);
    gpu.alloc(used);
    work.alloc(2048);
    auto words = (unsigned *)host.data;
    for (size_t i = 0; i < size / 4; ++i)
        words[i] = unsigned(i) * 0x9e3779b9u;
    CHECK(cudaMemcpy(gpu.data, host.data + hostLayers * plane * 3, size - hostLayers * plane * 3,
                     cudaMemcpyHostToDevice));
    Bank raw[layers], live[layers];
    vector<Directory> table(layers);
    std::mt19937 rng(77);
    for (int i = 0; i < layers; i++) {
        raw[i] = {host.data + plane * 3 * i, gpu.data + plane * 3 * std::max(0, i - hostLayers), pageBytes,
                  pageBytes, 256};
        int dest = i == 2 ? 0 : i == 0 ? 2 : i;
        live[i] = {nullptr, gpu.data + dest * slots * 3ull * pageBytes, pageBytes, pageBytes, slots};
        auto s = table[i].slot;
        for (int k = 0; k < 256; k++)
            s[k] = k < slots ? slots - 1 - k : -1;
        if (i != 2)
            std::shuffle(s, s + 256, rng);
    }
    relocateBanks(nullptr, gpu.data, used, raw, live, hostLayers, table, work.data, work.size);
    vector<Byte> temp(3 * slots * pageBytes);
    for (int i = 0; i < layers; i++) {
        CHECK(cudaMemcpy(temp.data(), live[i].base, temp.size(), cudaMemcpyDeviceToHost));
        for (int e = 0; e < 256; e++) {
            int slot = table[i].slot[e];
            if (slot < 0)
                continue;
            for (int p = 0; p < 3; p++)
                require(!memcmp(temp.data() + (p * slots + slot) * pageBytes,
                                raw[i].backing + (p * 256 + e) * pageBytes, pageBytes),
                        "page mismatch");
        }
    }
    printf("verified %zu relocated bytes, including cycles, shuffled slots and host loads\n", used);
} catch (const std::exception &ex) {
    fprintf(stderr, "%s\n", ex.what());
    return 1;
}