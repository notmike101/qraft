#pragma once
#include <algorithm>
#include <istream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace proposal {
// Shortlist the proposer only. Build once from decoded tokenizer pieces
// and the initial prompt before any token is generated.
inline int codeRank(int id, const std::string &piece) {
    bool punctuation = true, joined = false;
    for (unsigned char c : piece) {
        if (c >= 128)
            return 4 * id;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
            punctuation = false;
        if (c == '.' || c == '_')
            joined = true;
    }
    return punctuation ? id : joined ? 2 * id : 4 * id;
}

inline std::vector<int> readRanks(std::istream &in, int n) {
    std::vector<bool> seen(n);
    std::vector<int> ids;
    for (int id; in >> std::ws && !in.eof();) {
        if (!(in >> id) || id < 0 || id >= n || seen[id])
            throw std::invalid_argument("invalid source token rank");
        seen[id] = true;
        ids.push_back(id);
    }
    if (ids.empty() || !in.eof() || in.bad())
        throw std::invalid_argument("empty or unreadable source ranking");
    return ids;
}

inline std::vector<int> codeRows(const std::vector<std::string> &pieces, const std::vector<int> &prompt,
                                 int rows, const std::vector<int> &source = {}) {
    const int n = int(pieces.size());
    if (rows <= 0 || rows > n)
        throw std::invalid_argument("invalid code shortlist size");
    std::vector<int> counts(n), ids(n), rank(n);
    std::iota(ids.begin(), ids.end(), 0);
    for (int id : prompt) {
        if (id < 0 || id >= n)
            throw std::invalid_argument("prompt token range");
        ++counts[id];
    }
    // Reserve up to a quarter of the table for frequent prompt pieces.
    // Break ties deterministically. Every remaining row competes by rank.
    int keep =
        std::min(rows / 4, int(std::count_if(counts.begin(), counts.end(), [](int c) { return c > 0; })));
    std::partial_sort(ids.begin(), ids.begin() + keep, ids.end(),
                      [&](int x, int y) { return counts[x] != counts[y] ? counts[x] > counts[y] : x < y; });
    for (int id = 0; id < n; ++id)
        rank[id] = codeRank(id, pieces[id]);
    // The optional source ranking was built offline, independently of
    // the request. Prompt entries already selected consume no extra row.
    for (int i = 0; i < int(source.size()); ++i)
        rank.at(source[i]) = i - int(source.size());
    if (rows < n)
        std::nth_element(ids.begin() + keep, ids.begin() + rows, ids.end(),
                         [&](int x, int y) { return rank[x] != rank[y] ? rank[x] < rank[y] : x < y; });
    ids.resize(rows);
    std::sort(ids.begin(), ids.end());
    return ids;
}
} // namespace proposal
