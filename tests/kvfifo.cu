#include "../src/engine.cuh"
#include <random>
#include <numeric>

// Cover physical addressing, protected FIFO wrap, suffix rows, and every
// word of the pages, independently of the model and query calibration.
__global__ void verifyPages(const unsigned *cache, const int *logical, const int *physical, int *bad) {
    int i = blockIdx.x;
    int slot = physical[i] - kvfifo::gap;
    if (slot < 0 || slot >= kvfifo::capacity + kvfifo::reserve) {
        if (!threadIdx.x)
            atomicAdd(bad, 1);
        return;
    }
    for (int j = threadIdx.x; j < 2048; j += 256)
        if (cache[slot * 2048 + j] != unsigned(logical[i] * 2048 + j))
            atomicAdd(bad, 1);
}
__global__ void initTail(unsigned *p, size_t words, int layer) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < words)
        p[i] = unsigned(i) ^ unsigned(layer * 0x91919u);
}
__global__ void checkTail(const unsigned *p, size_t words, int layer, int *bad) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < words && p[i] != (unsigned(i) ^ unsigned(layer * 0x91919u)))
        atomicExch(bad, 1);
}
static void testSuffix(int cap, int occupied) {
    namespace k = kvfifo;
    k::Layout layout(cap);
    Arena storage;
    storage.alloc(layout.layer * k::count + 512);
    auto ptr = storage.get<Byte>(layout.layer * k::count);
    auto bad = storage.get<int>(1);
    CHECK(cudaMemset(bad, 0, 4));
    size_t words = size_t(occupied - k::firstSuffix) * k::rowBytes / 4;
    unsigned blocks = unsigned((words + 255) / 256);
    for (int i = k::first; i < 10; ++i)
        initTail<<<blocks, 256>>>((unsigned *)(ptr + layout.before(i) + k::prefix * k::page), words, i);
    for (int i = 9; i >= k::first; --i) {
        layout.preserve(nullptr, ptr, i, occupied);
        CHECK(cudaMemset(ptr + layout.after(i), 0xff, k::capacity * k::page));
    }
    CHECK(cudaMemset(ptr, 0xcd, k::reclaimed));
    for (int i = k::first; i < 10; ++i)
        checkTail<<<blocks, 256>>>((unsigned *)(ptr + layout.after(i) + k::capacity * k::page), words, i, bad);
    int errors;
    CHECK(cudaMemcpy(&errors, bad, 4, cudaMemcpyDeviceToHost));
    require(!errors, "suffix relocation mismatch");
    printf("exact suffix cap=%d occupied=%d words=%zu\n", cap, occupied, words * k::count);
}
int main() try {
    namespace k = kvfifo;
    size_t free, all;
    CHECK(cudaMemGetInfo(&free, &all));
    require(free > 6ull * 1024 * MiB, "GPU busy");
    testSuffix(150512, 150001);
    testSuffix(185344, 177017);
    testSuffix(200960, 192574);
    testSuffix(227840, 219602);
    testSuffix(262144, 262143);
    Arena host, device;
    host.alloc(k::full, true);
    device.alloc(k::keptBytes + 2 * MiB);
    auto backing = host.get<unsigned>(k::full / 4);
    std::iota(backing, backing + k::full / 4, 0u);
    auto cache = device.get<unsigned>(k::keptBytes / 4);
    auto ids = device.get<int>(4096), orig = device.get<int>(4096), bad = device.get<int>(1);
    auto table = device.get<k::Directory>(1);
    auto expected = std::make_unique<k::Directory>(), observed = std::make_unique<k::Directory>();
    std::fill_n(expected->slot, k::prefix, -1);
    for (int i = 0; i < k::capacity; i++)
        expected->owner[i] = expected->slot[i] = i;
    expected->cursor = k::capacity - 46;
    CHECK(cudaMemcpy(table, expected.get(), sizeof(*table), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(bad, 0, 4));
    k::gather<<<k::capacity, 256>>>(table, (const uint4 *)backing, (uint4 *)cache);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(cache + k::capacity * 2048, backing + k::prefix * 2048, k::reserve * k::page,
                     cudaMemcpyHostToDevice));
    std::mt19937 rng(192);
    vector<int> pool(k::prefix + k::reserve);
    std::iota(pool.begin(), pool.end(), 0);
    int checked = 0;
    for (int step = 0; step < 176; step++) {
        int b = step < 144 ? 1 : (step - 144) % 8 + 1;
        vector<int> keys(512 * b);
        if (step == 0)
            std::iota(keys.begin(), keys.end(), 0);
        else if (step == 1) {
            for (int i = 0; i < 511; i++)
                keys[i] = (expected->cursor + i) % k::capacity;
            keys.back() = k::capacity + 7;
        } else if (step == 2)
            std::iota(keys.begin(), keys.end(), k::capacity + 512);
        else if (step == 3)
            std::iota(keys.begin(), keys.end(), k::prefix + k::reserve - 512);
        else {
            std::shuffle(pool.begin(), pool.end(), rng);
            std::copy_n(pool.begin(), keys.size(), keys.begin());
            if (step >= 152 && b > 1)
                for (int t = 1; t < b; t++)
                    std::copy_n(keys.begin(), (step % 2) ? 512 : 256, keys.begin() + 512 * t);
        }
        for (int t = 0; t < b; t++)
            std::sort(keys.begin() + 512 * t, keys.begin() + 512 * (t + 1));
        checked += int(keys.size());
        CHECK(cudaMemcpy(ids, keys.data(), 2048 * b, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(orig, keys.data(), 2048 * b, cudaMemcpyHostToDevice));
        if (step < 144)
            k::resolve<<<1, 512>>>(table, ids);
        else
            k::resolveBlock<<<1, 512>>>(table, ids, b);
        k::fill<<<64, 256>>>(table, (const uint4 *)backing, (uint4 *)cache);
        verifyPages<<<512 * b, 256>>>(cache, orig, ids, bad);
        auto &d = *expected;
        d.misses = 0;
        vector<bool> busy(k::capacity);
        for (int key : keys)
            if (key < k::prefix && d.slot[key] >= 0)
                busy[d.slot[key]] = true;
        for (int key : keys)
            if (key < k::prefix && d.slot[key] < 0) {
                while (busy[d.cursor])
                    d.cursor = (d.cursor + 1) % k::capacity;
                int slot = d.cursor;
                d.slot[d.owner[slot]] = -1;
                d.owner[slot] = key;
                d.slot[key] = slot;
                d.cursor = (slot + 1) % k::capacity;
                d.misses++;
                d.total++;
            }
        CHECK(cudaMemcpy(observed.get(), table, sizeof(d), cudaMemcpyDeviceToHost));
        require(observed->cursor == d.cursor && observed->total == d.total && observed->misses == d.misses &&
                    !memcmp(d.slot, observed->slot, sizeof(d.slot)) &&
                    !memcmp(d.owner, observed->owner, sizeof(d.owner)),
                "FIFO directory mismatch");
    }
    int errors;
    CHECK(cudaMemcpy(&errors, bad, 4, cudaMemcpyDeviceToHost));
    require(!errors, "KV page data mismatch");
    printf("176 steps, %d full pages checked, %d exact FIFO fills\n", checked, expected->total);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
