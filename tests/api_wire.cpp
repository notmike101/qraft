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
    std::istringstream in("8 0.7 0.9 20 0 1.5 1 off 1 42 3 1\nsystem 78 -\nuser 6869 -\nassistant - 7072696f72\n454e44\n");
    Request r;
    assert(readRequest(in, r));
    assert(r.maxTokens == 8 && r.seed == 42 && r.messages[1].content == "hi");
    assert(r.messages[2].content.empty() && r.stops[0] == "END");
    assert(r.effort == "off" && r.preserving && r.sampling.topK == 20 && r.sampling.presence == 1.5);
    assert(r.messages[2].reasoning == "prior");
    assert(!readRequest(in, r));
    std::istringstream constrained("8 0 1 20 0 0 1 off 1 42 1 0 TOOL 7b7d\nuser 6869 -\n"
                                   "8 0 1 20 0 0 1 high 1 42 1 0\nuser 6869 -\n");
    assert(readRequest(constrained,r) && r.toolShape=="{}");
    assert(readRequest(constrained,r) && r.toolShape.empty());
    bool rejected = false;
    try { std::istringstream bad("1 1 1 20 0 0 1 high 1 0 1 0\nadmin 78 -\n"); readRequest(bad, r); }
    catch (const std::exception &) { rejected = true; }
    assert(rejected);
    using namespace qraft_generation;
    const auto high = preset("high"), off = preset("off");
    assert(high.temperature == 1.0 && high.topP == .95 && high.topK == 20 && high.presence == 0.0);
    assert(off.temperature == .7 && off.topP == .8 && off.topK == 20 && off.presence == 1.5);
    assert(preset("low").temperature == high.temperature && preset("xhigh").topP == high.topP);
    assert(!validEffort("medium"));
    assert(parseDouble("0.7")==.7 && parseTopK("-1")==0);
    bool invalidNumber=false;
    try { parseDouble("0.7junk"); } catch(const std::exception &) { invalidNumber=true; }
    assert(invalidNumber);
    Sampling settings = high;
    settings.temperature = 0;
    TokenHistory history(4);
    history.addGenerated(0);
    settings.presence = 1.5;
    std::mt19937 rng(17);
    assert(draw({4,3,2,1},settings,history,rng)==1);
    TokenHistory promptOnly(4); promptOnly.addPrompt(0);
    assert(draw({4,3,2,1},settings,promptOnly,rng)==0);
    assert(draw({4,3,2,1},settings,TokenHistory(4),rng)==0);
    settings.presence = 0; settings.repetition = 2;
    history.addPrompt(1);
    assert(draw({4,5,3,1},settings,history,rng)==2);
    settings = high; settings.topK=1;
    for (int i=0;i<16;++i) assert(draw({1,5,3,2},settings,history,rng)==1);
    settings.topK=0; settings.minP=.9;
    for (int i=0;i<16;++i) assert(draw({1,5,3,2},settings,history,rng)==1);
    settings.minP=0; settings.topP=.5;
    for (int i=0;i<16;++i) assert(draw({1,5,3,2},settings,history,rng)==1);
    const std::vector<qraft_generation::Message> messages{{"user","first",{}},{"assistant","answer","prior"},{"user","next",{}}};
    std::string rendered;
    auto append=[&](const std::string &x){ rendered += x; };
    renderChat(messages,"high",true,append,append);
    assert(rendered == "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nfirst<|im_end|>\n<|im_start|>assistant\n<think>prior</think>answer<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think>");
    rendered.clear(); renderChat(messages,"off",false,append,append);
    assert(rendered.find("prior")==std::string::npos);
    assert(rendered.substr(rendered.size()-15)=="<think></think>");
    std::istringstream historyFrame("8 0 1 20 0 0 1 off 1 42 2 0\nassistant_call 0a780a -\ntool 796573 -\n");
    assert(readRequest(historyFrame,r));
    rendered.clear();
    std::vector<std::string> controls;
    renderChat(r.messages,"off",true,append,[&](const std::string &x){ controls.push_back(x); append(x); });
    assert(rendered.find("<|im_start|>assistant\n<think></think><tool_call>\nx\n</tool_call><|im_end|>\n"
                         "<|im_start|>tool\nyes\n<|im_end|>\n<|im_start|>assistant\n<think></think>")!=std::string::npos);
    assert(std::count(controls.begin(),controls.end(),"<tool_call>")==1);
    assert(std::count(controls.begin(),controls.end(),"</tool_call>")==1);
    std::string reasoning,answer;
    auto split=[&](bool thinking,const std::string &piece){ (thinking?reasoning:answer)+=piece; };
    ReasoningOutput channels(true,{});
    assert(!channels.push(42,"plan",split));
    assert(!channels.push(248069,"</think>",split));
    assert(!channels.push(43,"answer",split));
    channels.finish(split);
    assert(reasoning=="plan" && answer=="answer");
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
