// Compare the fused router against the original reduction. The order of
// concurrent cache misses may vary, so invert slots to logical expert IDs.
#include "../src/engine.cuh"
#include <random>
#include <array>
int main() try {
    Arena buf;
    buf.alloc(2 * MiB);
    auto table = buf.get<Directory>(1);
    F scores = buf.get<float>(2048);
    F a = buf.get<float>(64), b = buf.get<float>(64);
    int *ref = buf.get<int>(64), *out = buf.get<int>(64), *peers = buf.get<int>(64);
    std::mt19937 rng(631);
    int trials = 0, misses = 0;
    for (int width : {2, 4, 8})
        for (int trial = 0; trial < 192; trial++) {
            Directory before{};
            int active = width * 8;
            for (int i = 0; i < 256; i++) {
                before.slot[i] = i < 192 ? i : -1;
                before.heat[i] = float(rng() % 5);
            }
            before.limit = 192;
            before.keep = (trial % 4) * 32;
            before.loaded = 192 - ((trial / 6) % 4) * 24;
            for (int i = before.loaded; i < 192; i++)
                before.slot[i] = -1;
            std::array<float, 2048> logits{};
            for (int i = 0; i < width * 256; i++) {
                int e = i % 256, t = i / 256;
                switch (trial % 6) {
                case 0:
                    logits[i] = e % 2 ? 0.f : -0.f;
                    break;
                case 1:
                    logits[i] = e / 8 == 24 + t ? 42.f : -42.f;
                    break;
                case 2:
                    logits[i] = float(e % 13);
                    break;
                case 3:
                    logits[i] = float(int(rng() % 4) - 2);
                    break;
                case 4:
                    logits[i] = e >= 248 ? 1000.f : -1000.f;
                    break;
                default:
                    logits[i] = float(int(rng() % 65000) - 32500) / 621.f;
                }
            }
            CHECK(cudaMemcpy(table, &before, sizeof(before), cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(scores, logits.data(), width * 256 * 4, cudaMemcpyHostToDevice));
            route<<<width, 256>>>(scores, ref, a);
            if (trial >= 96 && width == 2)
                lookupBank<true, false, true, true><<<1, 256>>>(table, out, .999f, active, peers, scores, b);
            else if (trial >= 96)
                lookupBank<true, true, true, true><<<1, 256>>>(table, out, .999f, active, peers, scores, b);
            else if (width == 2)
                lookupBank<true, false, true><<<1, 256>>>(table, out, .999f, active, peers, scores, b);
            else
                lookupBank<true, true, true><<<1, 256>>>(table, out, .999f, active, peers, scores, b);
            CHECK(cudaGetLastError());
            Directory after;
            std::array<float, 64> sa, sb;
            std::array<int, 64> gold, slots, links;
            auto read = [&](auto &array, auto *p) {
                CHECK(cudaMemcpy(array.data(), p, active * 4, cudaMemcpyDeviceToHost));
            };
            read(sa, a);
            read(sb, b);
            read(gold, ref);
            read(slots, out);
            read(links, peers);
            CHECK(cudaMemcpy(&after, table, sizeof(after), cudaMemcpyDeviceToHost));
            require(!memcmp(sa.data(), sb.data(), active * 4), "router coefficients");
            std::array<int, 192> inverse;
            inverse.fill(-1);
            int missing = 0;
            for (int i = 0; i < 256; i++) {
                int slot = after.slot[i];
                if (slot < 0)
                    continue;
                require(slot < 192 && inverse[slot] == -1, "bad slot ownership");
                inverse[slot] = i;
                if (before.slot[i] < 0)
                    missing++;
            }
            for (int i = 0; i < before.keep; i++)
                require(after.slot[i] == i, "evicted protected expert");
            require(after.loaded == std::min(192, before.loaded + missing), "vacancy count");
            for (int i = 0; i < 192; i++)
                require((inverse[i] >= 0) == (i < after.loaded), "vacancy ownership");
            require(missing == after.count && after.faults == missing && after.calls == width, "miss counts");
            if (trial % 6 == 1)
                require(missing == active, "all-miss case");
            misses += missing;
            for (int i = 0; i < active; i++) {
                require(slots[i] >= 0 && slots[i] < 192 && inverse[slots[i]] == gold[i], "expert ID");
                vector<int> group;
                int rank = 0;
                for (int j = 0; j < active; j++)
                    if (gold[i] == gold[j]) {
                        group.push_back(j);
                        rank += j < i;
                    }
                int want = -1;
                if (rank % (width == 2 ? 2 : 4) == 0) {
                    int last = int(group.size()) - 1;
                    want = group[std::min(rank + 1, last)];
                    if (rank + 2 <= last)
                        want |= group[rank + 2] << 8 | group[std::min(rank + 3, last)] << 16;
                }
                require(links[i] == want, "route grouping");
            }
            trials++;
        }
    printf("exact routing, coefficients, bank ownership and peer groups in %d trials, %d cache misses\n",
           trials, misses);
    return 0;
} catch (std::exception &err) {
    fprintf(stderr, "%s\n", err.what());
    return 1;
}