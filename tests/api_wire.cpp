#include "../src/api_wire.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <sstream>
int main() {
    using namespace qraft_api;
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
