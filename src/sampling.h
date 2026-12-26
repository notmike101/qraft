#pragma once
#include <random>
#include <numeric>
#include "model.h"
static int choose(vector<float> &v, bool sample, std::mt19937 &rand, vector<int> top = {}) {
    if (!sample)
        return int(std::max_element(v.begin(), v.end()) - v.begin());
    if (top.empty()) {
        top.resize(v.size());
        std::iota(top.begin(), top.end(), 0);
        std::partial_sort(top.begin(), top.begin() + 20, top.end(), [&](int a, int b) { return v[a] > v[b]; });
    }
    vector<double> w;
    for (int i = 0; i < 20; i++)
        w.push_back(exp(double(v[top[i]] - v[top[0]])));
    double cut = .95 * std::accumulate(w.begin(), w.end(), 0.);
    size_t k = 0;
    do {
        cut -= w[k++];
    } while (cut > 0 && k < w.size());
    return top[std::discrete_distribution<int>(w.begin(), w.begin() + k)(rand)];
}
