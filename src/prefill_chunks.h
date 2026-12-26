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
