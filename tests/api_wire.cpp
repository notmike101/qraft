#include "../src/api_wire.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <sstream>
int main() {
    using namespace qraft_api;
    // Usage includes every sampled token, but EOS is never emitted.
    std::vector<int> emitted;
    auto emitToken = [&](int token) { emitted.push_back(token); return false; };
    for (int eos : {248044, 248046}) {
        emitted.clear();
        auto immediate = generate(8, [&](int) { return eos; }, emitToken);
        assert(immediate.stopped && immediate.count == 1 && emitted.empty());
        auto normal = generate(8, [&](int k) { return k == 0 ? 42 : eos; }, emitToken);
        assert(normal.stopped && normal.count == 2 && emitted == std::vector<int>{42});
    }
    emitted.clear();
    auto capped = generate(3, [](int k) { return k+1; }, emitToken);
    assert(!capped.stopped && capped.count == 3 && emitted.size() == 3);
    auto stringStop = generate(8, [](int k) { return k+1; }, [](int token) { return token == 2; });
    assert(stringStop.stopped && stringStop.count == 2);
    const std::string unicode = "\xe2\x82\xac\n";
    assert(unhex(hex(unicode)) == unicode && unhex(hex("")) == "");
    std::istringstream in("8 0.7 0.9 42 3 1\nsystem 78\nuser 6869\nassistant -\n454e44\n");
    Request r;
    assert(readRequest(in, r));
    assert(r.maxTokens == 8 && r.seed == 42 && r.messages[1].content == "hi");
    assert(r.messages[2].content.empty() && r.stops[0] == "END");
    assert(!readRequest(in, r));
    bool rejected = false;
    try { std::istringstream bad("1 1 1 0 1 0\nadmin 78\n"); readRequest(bad, r); }
    catch (const std::exception &) { rejected = true; }
    assert(rejected);
    StopBuffer stop({"END", "xy"});
    std::string output;
    auto emit = [&](const std::string &x) { output += x; };
    assert(!stop.push("abcE", emit));
    assert(output == "abc");
    assert(stop.push("NDtrailing", emit));
    assert(output == "abc");
    StopBuffer partial({"!"});
    assert(!partial.push(unicode, emit));
    partial.finish(emit);
    assert(output == "abc" + unicode);
}
