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
template <class Draw> Decision verify(const std::vector<int> &proposed, int remaining, Draw target) {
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
    }
    return d;
}
