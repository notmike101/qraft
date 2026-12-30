#include "../src/tool_grammar.h"
#include "../src/speculation.h"
#include <iostream>
using namespace qraft_tool;
static void check(bool ok) {
    if (!ok)
        throw std::runtime_error("tool grammar assertion");
}
int main() {
    const std::string program = R"({"tool":"lookup","args":{"s":?}})";
    for (std::string bad : {"?", "[]", "{\"x\":?,}", "{\"x\":?,\"x\":?}", "{}{}", "{\"x\":true}", "{\"x\":?} ",
                            "{\"x\":", "{\"\":?}"}) {
        try {
            Grammar g(bad);
            check(false);
        } catch (const std::invalid_argument &) {
        }
    }
    std::string valid = R"( { "tool": "lookup", "args": { "s":"comma, } \" \\ \n \uD834\uDD1E )";
    valid += "\xf0\x90\x80\x80\" } }";
    for (size_t i = 1; i < valid.size(); ++i) {
        Grammar g(program);
        check(g.push(valid.substr(0, i)) && !g.done());
        check(g.push(valid.substr(i)) && g.done() && !g.push(" "));
    }
    Grammar g(program);
    check(!g.push(valid + " prose") && !g.push(valid + valid) && !g.push("{}") && !g.push(""));
    check(g.push(R"({"tool":"lookup","args":{"s":")"));
    for (const std::string &bad :
         {"\n", "\\x", "\\uDC00", "\\uD800\\u1234", "\xc0", "\xed\xa0", "\xf4\x90", "\x80", "\"}} x"})
        check(!g.push(bad));
    check(g.push("\"}}") && g.done());
    Grammar object("{}");
    std::vector<std::string> pieces = {"{}", "{}x", "x", "{}{}", "{", ""};
    std::vector<float> logits(pieces.size(), 1.f);
    check(object.mask(logits, pieces) == 2 && std::isfinite(logits[0]) && std::isfinite(logits[4]) &&
          !object.done());
    for (int mode = 0; mode < 3; ++mode) {
        Grammar cursor("{}");
        int draws = 0;
        auto d = verifyUntil(
            std::vector<int>{1, mode == 1 ? 3 : 2, 4}, mode == 2 ? 1 : 5,
            [&](int i) {
                ++draws;
                check(cursor.push(i == 0 ? "{" : "}"));
                return i + 1;
            },
            [&] { return cursor.done(); });
        check(!d.eos && draws == (mode == 2 ? 1 : 2) && d.accepted == (mode == 0 ? 2 : 1));
        check(d.emitted.size() == size_t(draws) && cursor.done() == (mode != 2));
    }
    // Exercise every byte as a lead and as a continuation at every split.
    std::vector<std::string> vocab = pieces;
    for (unsigned i = 0; i < 256; ++i) {
        vocab.emplace_back(1, char(i));
        vocab.push_back(std::string(1, char(i)) + "\"}}");
        vocab.push_back(std::string("abc") + char(i));
    }
    for (size_t i = 0; i < valid.size(); ++i)
        vocab.push_back(valid.substr(i));
    for (auto s : {"a\"}}", "a\"}} ", "\\\"", "\\uD834\\uDD1E", "\\x", "x\n", "\"}}", "  "})
        vocab.push_back(s);
    Grammar::Index idx(vocab);
    Grammar ref(program);
    for (unsigned char c : valid) {
        std::vector<float> a(vocab.size(), 2.f);
        a[1] = std::numeric_limits<float>::quiet_NaN();
        a[5] = a[9] = std::numeric_limits<float>::infinity();
        auto b = a;
        check(ref.mask(a, vocab) == idx.mask(ref, b) && a == b);
        check(ref.push(std::string(1, char(c))));
    }
    check(ref.done());
    std::vector<std::string> full(248320, "a");
    std::vector<float> v(full.size(), 1.f);
    Grammar open(R"({"s":?})");
    check(open.push("{\"s\":\""));
    check(Grammar::Index(full).mask(open, v) == 248044 && !std::isfinite(v[248044]));
    auto ordinary = verify({1, 2}, 4, [](int i) { return i + 1; });
    check(ordinary.accepted == 2 && ordinary.emitted.size() == 3 && !ordinary.eos);
    std::cout << "grammar, token masking, terminal acceptance and rollback boundaries passed\n";
}
