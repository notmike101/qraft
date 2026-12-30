#pragma once
#include "model.h"
#include "categories.h"
#include "generation_settings.h"
struct Tokenizer {
    std::unordered_map<string, int> vocab, rank;
    vector<string> piece;
    static std::wstring wide(const string &s) {
        int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), int(s.size()), nullptr, 0);
        require(n || s.empty(), "UTF8 required");
        std::wstring w(n, 0);
        MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
        return w;
    }
    static string utf8(const std::wstring &w) {
        string s(4 * w.size(), 0);
        int n =
            WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), int(s.size()), nullptr, nullptr);
        s.resize(n);
        return s;
    }
    explicit Tokenizer(const GGUF &f) {
        std::unordered_map<wchar_t, char> inv;
        for (int i = 0, j = 256; i < 256; i++) {
            int u = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : j++;
            inv[wchar_t(u)] = char(i);
        }
        auto bytes = [&](const string &s) {
            string d;
            for (wchar_t c : wide(s))
                d += inv.at(c);
            return d;
        };
        for (const string &s : f.tokens) {
            int id = int(piece.size());
            string x = id >= 248044 ? s : bytes(s);
            if (id < 248044)
                vocab[x] = id;
            piece.push_back(x);
        }
        for (const auto &s : f.merges) {
            auto i = s.find(' ');
            rank.emplace(bytes(s.substr(0, i)) + char(0) + bytes(s.substr(i + 1)), int(rank.size()));
        }
        require(piece.size() == 248320, "vocab size");
    }
    void encode(const string &s, vector<int> &dst) const {
        auto w = wide(s);
        // Greedy alternatives in Qwen4 pre-tokenizer order. Keep code point
        // boundaries so an astral symbol cannot be split into UTF-16 halves.
        vector<size_t> offset;
        vector<unsigned> cat, cp;
        for (size_t i = 0; i < w.size(); i++) {
            offset.push_back(i);
            unsigned c = w[i];
            if (c >= 0xd800 && c < 0xdc00)
                c = 0x10000 + ((c - 0xd800) << 10) + (w[++i] - 0xdc00);
            cp.push_back(c);
            auto p = std::upper_bound(std::begin(categories), std::end(categories), 8 * c + 7);
            cat.push_back(p[-1] % 8);
        }
        int count = int(cp.size());
        offset.push_back(w.size());
        for (int i = 0; i < 3; i++) {
            cat.push_back(5);
            cp.push_back(0);
        }
        auto newline = [&](int i) { return cp[i] == 10 || cp[i] == 13; };
        auto letter = [&](int i) { return cat[i] == 1 || cat[i] == 3; };
        for (int start = 0, end = 0; start < count; start = end) {
            if (cp[start] == '\'') {
                auto a = cp[start + 1] | 32, b = cp[start + 2] | 32;
                if (a == 's' || a == 't' || a == 'm' || a == 'd')
                    end += 2;
                else if (((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l'))
                    end += 3;
            }
            if (end == start) {
                if (!newline(start) && cat[start] != 1 && cat[start] != 2 && letter(start + 1))
                    end++;
                while (letter(end))
                    end++;
            }
            if (end == start && cat[start] == 2)
                end++;
            if (end == start) {
                if (cp[start] == ' ' && cat[start + 1] == 0)
                    end++;
                while (cat[end] == 0)
                    end++;
                if (end > start)
                    while (newline(end))
                        end++;
            }
            if (end == start) {
                int last = -1;
                while (cat[end] == 4) {
                    if (newline(end))
                        last = end;
                    end++;
                }
                if (last >= 0)
                    end = last + 1;
                else if (end < count && end > start + 1)
                    end--;
            }
            require(end > start && end <= count, "pre-tokenizer");
            auto b = utf8(w.substr(offset[start], offset[end] - offset[start]));
            auto v = vocab.find(b);
            if (v != vocab.end()) {
                dst.push_back(v->second);
                continue;
            }
            vector<string> a;
            for (char c : b)
                a.emplace_back(1, c);
            for (;;) {
                int best = INT_MAX, k = -1;
                for (int i = 1; i < (int)a.size(); ++i) {
                    auto r = rank.find(a[i - 1] + char(0) + a[i]);
                    if (r != rank.end() && r->second < best) {
                        best = r->second;
                        k = i;
                    }
                }
                if (k < 0)
                    break;
                a[k - 1] += a[k];
                a.erase(a.begin() + k);
            }
            for (auto &p : a)
                dst.push_back(vocab.at(p));
        }
    }
    vector<int> modelChat(const vector<qraft_generation::Message> &messages,const string &effort,
                          bool preserve=true) const {
        vector<int> ids;
        auto special=[&](const string &marker) {
            auto it=std::find(piece.begin()+248044,piece.end(),marker);
            require(it!=piece.end(),"unknown special "+marker);
            ids.push_back(int(it-piece.begin()));
        };
        qraft_generation::renderChat(messages,effort,preserve,[&](const string &text){encode(text,ids);},special);
        return ids;
    }
    // Legacy template is pinned for frozen benchmark fixtures.
    vector<int> chat(const string &prompt, bool continuation = false) const {
        vector<int> ids;
        auto special = [&](string p) {
            auto it = std::find(piece.begin() + 248044, piece.end(), p);
            require(it != piece.end(), "unknown special " + p);
            ids.push_back(int(it - piece.begin()));
        };
        if (!continuation) {
            special("<|im_start|>");
            encode("system\nReasoning effort is set to off.", ids);
        }
        special("<|im_end|>");
        encode("\n", ids);
        special("<|im_start|>");
        encode("user\n", ids);
        encode(prompt, ids);
        special("<|im_end|>");
        encode("\n", ids);
        special("<|im_start|>");
        encode("assistant\n", ids);
        special("<think>");
        special("</think>");
        return ids;
    }
};
