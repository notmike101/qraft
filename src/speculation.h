#pragma once
#include <vector>
inline bool stopToken(int t) {
    return t == 248046 || t == 248044;
}
struct Decision {
    int accepted = 0;
    bool eos = false;
    std::vector<int> emitted;
};
// Coupled target sampling. Only target draws consume random numbers.
// A proposal is a prediction of the next draw, never a replacement for it.
template <class Draw, class Complete>
Decision verifyUntil(const std::vector<int> &proposed, int remaining, Draw target, Complete complete) {
    Decision d;
    for (int j = 0; j <= int(proposed.size()) && remaining > 0; j++, remaining--) {
        int t = target(j);
        if (stopToken(t)) {
            d.eos = true;
            break;
        }
        d.emitted.push_back(t);
        if (j == int(proposed.size()) || t != proposed[j])
            break;
        d.accepted++;
        // A matching closing token belongs to the accepted prefix. Do not
        // sample a bonus token or commit any later speculative state.
        if (complete()) break;
    }
    return d;
}
template <class Draw> Decision verify(const std::vector<int> &proposed, int remaining, Draw target) {
    return verifyUntil(proposed, remaining, target, [] { return false; });
}
