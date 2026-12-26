#pragma once
#include "tokenizer.h"
inline vector<int> benchmarkPrompt(Tokenizer &tok, int occupied, int cap, const string &prompt,
                                   const string &corpus = "") {
    if (!occupied)
        return tok.chat(prompt);
    require(occupied <= cap && occupied >= 128, "occupied count");
    auto ids = tok.chat("Review these Python source files. The registry key for module violet is 730619.\n");
    ids.resize(ids.size() - 7);
    vector<int> suffix;
    tok.encode("\nEnd of files. " + prompt, suffix);
    auto tail = tok.chat("");
    suffix.insert(suffix.end(), tail.end() - 7, tail.end());
    require(ids.size() + suffix.size() < size_t(occupied), "fixture too short");
    int target = occupied - int(suffix.size());
    if (!corpus.empty()) {
        std::ifstream file(corpus, std::ios::binary);
        require(file.good(), "corpus");
        string line;
        while (int(ids.size()) < target && std::getline(file, line))
            tok.encode(line + "\n", ids);
        require(int(ids.size()) >= target, "short corpus");
    }
    for (int j = 0; int(ids.size()) < target; j++) {
        string k = std::to_string(j);
        tok.encode("\n# src/module_" + k + ".py\ndef validate_" + k + "(items, limit=" + k +
                       "):\n"
                       "    unique = set()\n    for item in items:\n        if item in unique:\n"
                       "            raise ValueError('duplicate item')\n        unique.add(item)\n"
                       "    return sorted(unique)[:limit]\n",
                   ids);
    }
    ids.resize(target);
    ids.insert(ids.end(), suffix.begin(), suffix.end());
    return ids;
}
