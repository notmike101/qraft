#include "../src/engine.cuh"
#include <random>
#include <numeric>

// Cover physical addressing, protected FIFO wrap, suffix rows, and every
// word of the pages, independently of the model and query calibration.
__global__ void verifyPages(const unsigned *cache, const int *logical, const int *physical, int *bad, int capacity, int window) {
    int i = blockIdx.x;
    int slot = physical[i] - (window - capacity);
    if (slot < 0 || slot >= capacity + kvfifo::reserve) {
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
static void testSuffix(int cap, int occupied, bool split, int window = kvfifo::prefix) {
    namespace k = kvfifo;
    k::Layout layout(cap, split, window);
    size_t cursor = k::removedAfter(k::first - 1, split, window);
    for (int i = k::first; i < 10; ++i) {
        require(layout.after(i) == cursor, "noncontiguous compact KV");
        cursor += layout.layer - (window - k::pages(i, split)) * k::page;
    }
    require(cursor == layout.layer * k::count, "KV layout budget");
    Arena storage;
    storage.alloc(layout.layer * k::count + 512);
    auto ptr = storage.get<Byte>(layout.layer * k::count);
    auto bad = storage.get<int>(1);
    CHECK(cudaMemset(bad, 0, 4));
    size_t words = size_t(occupied - window * 4) * k::rowBytes / 4;
    unsigned blocks = unsigned((words + 255) / 256);
    for (int i = k::first; i < 10; ++i)
        initTail<<<blocks, 256>>>((unsigned *)(ptr + layout.before(i) + window * k::page), words, i);
    for (int i = 9; i >= k::first; --i) {
        layout.preserve(nullptr, ptr, i, occupied);
        CHECK(cudaMemset(ptr + layout.after(i), 0xff, k::pages(i, split) * k::page));
    }
    CHECK(cudaMemset(ptr, 0xcd, k::removedAfter(k::first - 1, split, window)));
    for (int i = k::first; i < 10; ++i)
        checkTail<<<blocks, 256>>>((unsigned *)(ptr + layout.after(i) + k::pages(i, split) * k::page), words, i, bad);
    int errors;
    CHECK(cudaMemcpy(&errors, bad, 4, cudaMemcpyDeviceToHost));
    require(!errors, "suffix relocation mismatch");
    printf("exact suffix split=%d cap=%d occupied=%d words=%zu\n", split, cap, occupied, words * k::count);
}
static void testPages(int capacity, int window, bool protect) {
    namespace k = kvfifo;
    const size_t bytes = (capacity + k::reserve) * k::page;
    Arena host, device;
    host.alloc(((window + k::reserve) * k::page), true);
    device.alloc(bytes + 2 * MiB);
    auto backing = host.get<unsigned>(((window + k::reserve) * k::page) / 4);
    std::iota(backing, backing + ((window + k::reserve) * k::page) / 4, 0u);
    auto cache = device.get<unsigned>(bytes / 4);
    auto ids = device.get<int>(4096), orig = device.get<int>(4096), bad = device.get<int>(1);
    auto table = device.get<k::Directory>(1);
    auto history = protect ? device.get<k::Touches>(1) : nullptr;
    auto actual = std::make_unique<k::Touches>();
    auto recent = std::make_unique<k::Touches>();
    if (protect)
        CHECK(cudaMemset(history, 0, sizeof(k::Touches)));
    int fallback = 0;
    auto expected = std::make_unique<k::Directory>(), observed = std::make_unique<k::Directory>();
    std::fill_n(expected->slot, window, -1);
    for (int i = 0; i < capacity; i++)
        expected->owner[i] = expected->slot[i] = i;
    expected->cursor = capacity - 46;
    CHECK(cudaMemcpy(table, expected.get(), sizeof(*table), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(bad, 0, 4));
    k::gather<<<capacity, 256>>>(table, (const uint4 *)backing, (uint4 *)cache);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(cache + capacity * 2048, backing + window * 2048, k::reserve * k::page,
                     cudaMemcpyHostToDevice));
    std::mt19937 rng(192);
    vector<int> pool(window + k::reserve);
    std::iota(pool.begin(), pool.end(), 0);
    int checked = 0;
    for (int step = 0; step < 176; step++) {
        int b = step < 144 ? 1 : (step - 144) % 8 + 1;
        vector<int> keys(512 * b);
        if (step == 0)
            std::iota(keys.begin(), keys.end(), 0);
        else if (step == 1) {
            for (int i = 0; i < 511; i++)
                keys[i] = (expected->cursor + i) % capacity;
            keys.back() = capacity + 7;
        } else if (step == 2)
            std::iota(keys.begin(), keys.end(), capacity + 512);
        else if (step == 3)
            std::iota(keys.begin(), keys.end(), window + k::reserve - 512);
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
        k::resolvePages(nullptr, table, ids, b, step >= 144, capacity, window, history);
        k::fill<<<64, 256>>>(table, (const uint4 *)backing, (uint4 *)cache);
        verifyPages<<<512 * b, 256>>>(cache, orig, ids, bad, capacity, window);
        auto &d = *expected;
        d.misses = 0;
        vector<bool> busy(capacity);
        int need = 0;
        ++recent->step;
        for (int key : keys) {
            if (key >= window)
                continue;
            if (d.slot[key] < 0) {
                ++need;
                continue;
            }
            busy[d.slot[key]] = true;
            recent->last[d.slot[key]] = recent->step;
        }
        if (protect) {
            auto exclude = busy;
            int available = 0;
            for (int i = 0; i < 512 * b; ++i) {
                int slot = (d.cursor + i) % capacity;
                int stamp = recent->last[slot];
                if (stamp && recent->step - stamp <= k::protection)
                    exclude[slot] = true;
                available += !exclude[slot];
            }
            if (available >= need)
                busy.swap(exclude);
            else
                ++fallback;
        }
        for (int key : keys)
            if (key < window && d.slot[key] < 0) {
                while (busy[d.cursor])
                    d.cursor = (d.cursor + 1) % capacity;
                int slot = d.cursor;
                recent->last[slot] = 0;
                d.slot[d.owner[slot]] = -1;
                d.owner[slot] = key;
                d.slot[key] = slot;
                d.cursor = (slot + 1) % capacity;
                d.misses++;
                d.total++;
            }
        CHECK(cudaMemcpy(observed.get(), table, sizeof(d), cudaMemcpyDeviceToHost));
        if (protect) {
            CHECK(cudaMemcpy(actual.get(), history, sizeof(k::Touches), cudaMemcpyDeviceToHost));
            require(!memcmp(actual.get(), recent.get(), sizeof(k::Touches)), "hit timestamps mismatch");
        }
        require(observed->cursor == d.cursor && observed->total == d.total && observed->misses == d.misses &&
                    !memcmp(d.slot, observed->slot, sizeof(d.slot)) &&
                    !memcmp(d.owner, observed->owner, sizeof(d.owner)),
                "FIFO directory mismatch");
    }
    int errors;
    CHECK(cudaMemcpy(&errors, bad, 4, cudaMemcpyDeviceToHost));
    require(!errors, "KV page data mismatch");
    printf("window=%d pages=%d protect=%d steps=176 checked=%d fills=%d fallback=%d\n",
           window, capacity, int(protect), checked, expected->total, fallback);
}

int main() try {
    size_t free, all;
    CHECK(cudaMemGetInfo(&free, &all));
    require(free > 6ull * 1024 * MiB, "GPU busy");
    for (bool split : {false, true}) {
        testSuffix(150512, 150001, split);
        testSuffix(185344, 177017, split);
        testSuffix(200960, 192574, split);
        testSuffix(227840, 219602, split);
        testSuffix(262144, 262143, split);
        testSuffix(200960, 192574, split, 40000);
        testSuffix(200960, 192574, split, 44000);
        testSuffix(200960, 192574, split, 48000);
        testSuffix(262144, 262143, split, 48000);
    }
    for (int n : {10000, 11000, 12000, 14000, 20000})
        for (int window : {37500, 40000, 44000, 48000})
            for (bool protect : {false, true})
                testPages(n, window, protect);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
