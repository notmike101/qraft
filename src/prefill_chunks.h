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
// planes in ascending chunk order. By default reserve a prefix large
// enough for all borrowed chunks. The opt-in plan exploits that order.
struct SweepPlan {
    int firstCache, layers, permanent, count;
    bool drain = false;
    constexpr int borrowed() const { return count > permanent ? count - permanent : 0; }
    constexpr int layer(int j) const { return firstCache + j % layers; }
    // At the last stage the input copy precedes every KV write for
    // that chunk, including when we copy a complete window at once.
    // For j = q * layers + r, layers <= 10 and r < layers, so
    // layers + 16*q >= j+1. One stripe of padding is enough to
    // keep even the current chunk disjoint from all unread planes.
    constexpr int prefix() const { return drain && borrowed() > layers ? layers : borrowed(); }
    constexpr int startRow(int j, int pos, int chunk) const {
        return pos + (prefix() + (j / layers) * 16) * chunk;
    }
};

constexpr SweepPlan cacheSweep(int pos, int cap, int chunk, int stop, int permanent, int limit,
                               bool drain = false) {
    int first = stop / 4; // QSA layers have indices 3, 7, ..., 39.
    int layers = 10 - first;
    SweepPlan plan{first, layers, permanent, limit, drain};
    while (plan.borrowed()) {
        int stripes = (plan.borrowed() + layers - 1) / layers;
        if (plan.prefix() + 16 * stripes <= (cap - pos) / chunk)
            break;
        --plan.count;
    }
    return plan;
}
