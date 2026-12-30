#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// A restricted JSON object grammar. The trusted compiler emits compact ordered
// objects with ASCII identifier keys, '?' string values and optional literal
// identifier values. Validate the program again before using it in the worker.
namespace qraft_tool {
class Grammar {
    std::string code;
    struct State {
        size_t at = 0;
        enum Mode { Outside, Literal, String, Escape, Hex, HighSlash, HighU, LowHex } mode = Outside;
        unsigned digits = 0, value = 0, continuation = 0, lo = 128, hi = 191;
    } state;
    struct Parser {
        std::string_view source;
        size_t i = 0;
        int fields = 0;
        static void check(bool ok) {
            if (!ok)
                throw std::invalid_argument("unsupported tool schema");
        }
        bool take(char c) {
            if (i == source.size() || source[i] != c)
                return false;
            ++i;
            return true;
        }
        std::string_view name() {
            check(take('"'));
            size_t start = i;
            while (i < source.size() && source[i] != '"') {
                char c = source[i++];
                check((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                      c == '-');
            }
            auto key = source.substr(start, i - start);
            check(!key.empty() && key.size() <= 64 && take('"'));
            return key;
        }
        void object(int depth) {
            check(depth <= 8 && take('{'));
            if (take('}'))
                return;
            std::vector<std::string_view> keys;
            do {
                auto key = name();
                check(++fields <= 64 && std::find(keys.begin(), keys.end(), key) == keys.end());
                keys.push_back(key);
                check(take(':'));
                if (take('?'))
                    continue;
                if (i < source.size() && source[i] == '"')
                    name();
                else
                    object(depth + 1);
            } while (take(','));
            check(take('}'));
        }
    };
    struct Cursor : State {
        std::string_view code;
        bool byte(unsigned char c) {
            if (at == code.size())
                return false; // reject a piece that would overshoot the closing brace
            if (mode == Outside) {
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
                    return true;
                if (code[at] == '?') {
                    if (c != '"')
                        return false;
                    mode = String;
                    return true;
                }
                if (code[at] != c)
                    return false;
                if (c == '"')
                    mode = Literal;
                ++at;
                return true;
            }
            if (mode == Literal) {
                if (code[at] != c)
                    return false;
                if (c == '"')
                    mode = Outside;
                ++at;
                return true;
            }
            if (mode == Escape) {
                if (c == 'u') {
                    mode = Hex;
                    digits = value = 0;
                    return true;
                }
                mode = String;
                return std::string_view("\"\\/bfnrt").find(char(c)) != std::string_view::npos;
            }
            if (mode == HighSlash) {
                mode = HighU;
                return c == '\\';
            }
            if (mode == HighU) {
                digits = value = 0;
                mode = LowHex;
                return c == 'u';
            }
            if (mode == Hex || mode == LowHex) {
                unsigned d;
                if (c >= '0' && c <= '9')
                    d = c - '0';
                else if (c >= 'a' && c <= 'f')
                    d = c - 'a' + 10;
                else if (c >= 'A' && c <= 'F')
                    d = c - 'A' + 10;
                else
                    return false;
                value = value * 16 + d;
                ++digits;
                if (mode == LowHex && ((digits == 1 && d != 13) || (digits == 2 && d < 12)))
                    return false;
                if (mode == Hex && digits == 2 && value >= 0xdc && value <= 0xdf)
                    return false;
                if (digits == 4)
                    mode = value >= 0xd800 && value <= 0xdbff ? HighSlash : String;
                return true;
            }
            if (continuation) {
                if (c < lo || c > hi)
                    return false;
                --continuation;
                lo = 128;
                hi = 191;
                return true;
            }
            if (c == '"') {
                ++at;
                mode = Outside;
            } else if (c == '\\')
                mode = Escape;
            else if (c < 32)
                return false;
            else if (c >= 128) {
                if (c < 0xc2 || c > 0xf4)
                    return false;
                continuation = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
                if (c == 0xe0)
                    lo = 0xa0;
                if (c == 0xed)
                    hi = 0x9f;
                if (c == 0xf0)
                    lo = 0x90;
                if (c == 0xf4)
                    hi = 0x8f;
            }
            return true;
        }
    };

  public:
    explicit Grammar(std::string_view program) : code(program) {
        Parser p{code};
        p.check(code.size() <= 8192);
        p.object(1);
        p.check(p.i == code.size());
    }
    bool done() const { return state.at == code.size(); }
    bool push(std::string_view piece) {
        if (piece.empty())
            return false;
        Cursor next{state, code};
        for (unsigned char c : piece)
            if (!next.byte(c))
                return false;
        state = next;
        return true;
    }
    // Bind once to the tokenizer's immutable pieces. A plain string fragment
    // can be screened independently of its field. Anything crossing the end
    // quote must consult the current schema suffix instead.
    class Index {
        const std::vector<std::string> &pieces;
        std::vector<unsigned char> first, inString;
        enum : unsigned char { Reject, Accept, Check };
      public:
        explicit Index(const std::vector<std::string> &vocab)
            : pieces(vocab), first(vocab.size()), inString(vocab.size()) {
            for (size_t i = 0; i < pieces.size() && i < 248044; ++i) {
                if (pieces[i].empty())
                    continue;
                first[i] = static_cast<unsigned char>(pieces[i].front());
                Cursor probe{State{}, "?"};
                probe.mode = State::String;
                inString[i] = Accept;
                for (unsigned char c : pieces[i]) {
                    if (!probe.byte(c)) {
                        inString[i] = Reject;
                        break;
                    }
                    if (probe.at) {
                        inString[i] = Check;
                        break;
                    }
                }
            }
        }
        Index(std::vector<std::string> &&) = delete;
        size_t mask(const Grammar &g, std::vector<float> &logits) const {
            if (g.done() || logits.size() != pieces.size())
                throw std::logic_error("invalid tool state");
            bool plain = g.state.mode == State::String && !g.state.continuation;
            unsigned char prefix[256] = {};
            if (!plain) {
                // NUL cannot start a JSON piece and also marks reserved IDs.
                for (int i = 1; i < 256; ++i) {
                    Cursor probe{g.state, g.code};
                    if (probe.byte(static_cast<unsigned char>(i)))
                        prefix[i] = Check;
                }
            }
            size_t count = 0;
            for (size_t i = 0; i < logits.size(); ++i) {
                auto action = plain ? inString[i] : prefix[first[i]];
                bool ok = action != Reject && std::isfinite(logits[i]);
                if (ok && action == Check) {
                    Cursor probe{g.state, g.code};
                    for (unsigned char c : pieces[i])
                        if (!probe.byte(c)) {
                            ok = false;
                            break;
                        }
                }
                if (ok)
                    ++count;
                else
                    logits[i] = -std::numeric_limits<float>::infinity();
            }
            return count;
        }
    };
    size_t mask(std::vector<float> &logits, const std::vector<std::string> &pieces) const {
        if (done() || logits.size() != pieces.size())
            throw std::logic_error("invalid tool state");
        size_t count = 0;
        Cursor next{state, code};
        for (size_t i = 0; i < logits.size(); ++i) {
            bool ok = i < 248044 && std::isfinite(logits[i]) && !pieces[i].empty();
            if (ok) {
                next = Cursor{state, code};
                for (unsigned char c : pieces[i])
                    if (!next.byte(c)) {
                        ok = false;
                        break;
                    }
            }
            if (ok)
                ++count;
            else
                logits[i] = -std::numeric_limits<float>::infinity();
        }
        return count;
    }
};
} // namespace qraft_tool
