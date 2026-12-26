#pragma once
#include "residency.cuh"
#include <functional>

// All three expert formats have plane strides divisible by 8 KiB.
// Each wave reads only pages that are not destinations in that wave.
constexpr int pageBytes = 8192;
__global__ void movePages(Byte *base, B host, const int2 *moves, bool mapped) {
    int2 m = moves[blockIdx.x];
    auto src = (const uint4 *)((mapped ? host : base) + size_t(m.x) * pageBytes);
    auto dst = (uint4 *)(base + size_t(m.y) * pageBytes);
    for (int j = threadIdx.x; j < pageBytes / 16; j += 256)
        dst[j] = src[j];
}

// Rearrange raw resident pages before converting their quantization layout.
// Defer host reads until all reusable GPU pages are out of harm's way.
inline void relocateBanks(cudaStream_t stream, Byte *base, size_t used, Bank *raw, Bank *live, int hostLayers,
                          const vector<Directory> &table, void *workspace, size_t capacity,
                          const std::function<void()> &onSubmitted = {}) {
    require(used % pageBytes == 0 && capacity >= sizeof(int2), "page alignment");
    int n = int(used / pageBytes);
    vector<int> src(n, -1);
    vector<bool> needed(n);
    vector<vector<int2>> batches;
    vector<int2> remote;
    B host = raw[0].backing;
    size_t bias = raw[hostLayers].backing - host;
    require(bias % pageBytes == 0, "backing alignment");
    for (int i = 0; i < 40; ++i) {
        Bank a = raw[i], b = live[i];
        if (i >= hostLayers)
            require(a.base - base == a.backing - host - ptrdiff_t(bias), "resident order");
        for (int e = 0; e < 256; e++) {
            int slot = table[i].slot[e];
            if (slot < 0)
                continue;
            require(slot < b.slots, "relocation slot");
            for (int p = 0; p < 3; ++p) {
                int stride = p == 2 ? a.down : a.gate;
                size_t from = (a.backing - host) + a.offset(p, 256) + size_t(e) * stride;
                size_t to = (b.base - base) + b.offset(p, b.slots) + size_t(slot) * stride;
                require((from | to | stride) % pageBytes == 0 && to + stride <= used, "plane bounds");
                for (int j = 0; j < stride; j += pageBytes) {
                    int s = int((from + j) / pageBytes), d = int((to + j) / pageBytes);
                    if (i < hostLayers)
                        remote.push_back(make_int2(s, d));
                    else {
                        s -= int(bias / pageBytes);
                        require(s >= 0 && s < n && !needed[s] && src[d] < 0, "invalid relocation");
                        needed[s] = true;
                        src[d] = s;
                    }
                }
            }
        }
    }
    // Follow chains starting at a destination whose old contents are expendable.
    // The next wave can overwrite this wave's sources after the stream barrier.
    vector<int> frontier;
    for (int d = 0; d < n; d++)
        if (!needed[d] && src[d] >= 0)
            frontier.push_back(d);
    auto copy = [&](const vector<int2> &list, bool mapped) {
        for (size_t i = 0; i < list.size();) {
            size_t count = std::min(capacity / sizeof(int2), list.size() - i);
            CHECK(cudaMemcpyAsync(workspace, list.data() + i, count * sizeof(int2), cudaMemcpyHostToDevice,
                                  stream));
            movePages<<<unsigned(count), 256, 0, stream>>>(base, host, (const int2 *)workspace, mapped);
            i += count;
        }
    };
    int waves = 0, moved = 0;
    while (!frontier.empty()) {
        // Keep the host arrays alive until the asynchronous copies finish.
        auto &local = batches.emplace_back();
        for (int d : frontier) {
            local.push_back(make_int2(src[d], d));
            src[d] = -1;
        }
        copy(local, false);
        moved += int(local.size());
        waves++;
        frontier.clear();
        for (auto m : local)
            if (src[m.x] >= 0)
                frontier.push_back(m.x);
    }
    // Fixed points need no work. Cycles have no empty page to start from,
    // so restore their original bytes from the immutable backing store.
    int cycles = 0;
    for (int d = 0; d < n; d++)
        if (src[d] >= 0 && src[d] != d) {
            remote.push_back(make_int2(src[d] + int(bias / pageBytes), d));
            cycles++;
        }
    copy(remote, true);
    // Keep all host move lists alive until the last DMA is complete, including
    // when the caller fails while building graphs behind the final page move.
    if (onSubmitted) {
        try {
            onSubmitted();
        } catch (...) {
            cudaStreamSynchronize(stream);
            throw;
        }
    }
    CHECK(cudaStreamSynchronize(stream));
    fprintf(stderr, "relocate waves=%d cycle_pages=%d d2d=%zu host=%zu metadata=%zu\n", waves, cycles,
            size_t(moved) * pageBytes, remote.size() * pageBytes, (moved + remote.size()) * sizeof(int2));
}