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
    auto ordinary = verify({1, 2}, 4, [](int i) { return i + 1; });
    check(ordinary.accepted == 2 && ordinary.emitted.size() == 3 && !ordinary.eos);
    std::cout << "grammar, token masking, terminal acceptance and rollback boundaries passed\n";
}
