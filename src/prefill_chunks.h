#pragma once

// Host-packed expert panels need at least 64 real rows per launch.
// Keep a whole chunk out of the sweep if its tail would be too short.
struct PrefillPlan {
    int sweepInput;
    int next;
};
constexpr PrefillPlan prefillPlan(int remaining, int chunk, bool packed) {
    const int tail = remaining % chunk;
    const bool split = packed && tail > 0 && tail < 64 && remaining > chunk;
    return {split ? remaining - tail : remaining,
            remaining <= chunk ? remaining : (split && remaining < 2 * chunk ? chunk / 2 : chunk)};
}

// A residual plane holds one 256-token chunk of 8,192 floats. One
// attention cache row holds 1,024 halves, so a plane spans 16 chunks.
// Late attention layers run only while the last sweep stage drains the
// planes in ascending chunk order. Reserve space for the first 'borrow'
// chunks *before* any borrowed plane. That prefix can fill its KV rows
// while all of the borrowed residuals are consumed.
struct SweepPlan {
    int firstCache, layers, permanent, count;
    constexpr int borrowed() const { return count > permanent ? count - permanent : 0; }
    constexpr int layer(int j) const { return firstCache + j % layers; }
    constexpr int startRow(int j, int pos, int chunk) const {
        return pos + (borrowed() + (j / layers) * 16) * chunk;
    }
};

constexpr SweepPlan cacheSweep(int pos, int cap, int chunk, int stop, int permanent, int limit) {
    int first = stop / 4; // QSA layers have indices 3, 7, ..., 39.
    int layers = 10 - first;
    int count = limit;
    while (count > permanent) {
        int borrow = count - permanent;
        int stripes = (borrow + layers - 1) / layers;
        if (borrow + 16 * stripes <= (cap - pos) / chunk)
            break;
        --count;
    }
    return {first, layers, permanent, count};
}
