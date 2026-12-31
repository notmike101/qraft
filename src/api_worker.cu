#include "engine.cuh"
#include "tokenizer.h"
#include "speculation.h"
#include "api_wire.h"
#include "tool_grammar.h"
#include <optional>
#include <random>
#include <numeric>

using qraft_api::Request;
namespace {
struct WorkerOptions {
    string root = "C:/models/Qwen4-35B-A3B";
    int cap=8192, chunk=64;
    bool graph=true;
    WorkerOptions(int argc, char **argv) {
        for(int i=1;i<argc;i++) {
            string k=argv[i];
            auto arg=[&] { require(i+1<argc,"missing "+k); return string(argv[++i]); };
            if(k=="--root") root=arg();
            else if(k=="--ctx") cap=std::stoi(arg());
            else if(k=="--chunk") chunk=std::stoi(arg());
            else if(k=="--no-graph") graph=false;
            else throw std::runtime_error("unknown "+k);
        }
        require(cap>=256 && cap<=200000 && chunk>=1 && chunk<=256 && chunk<=cap,"invalid context/chunk");
    }
};
int draw(Engine &engine,const Request &r,std::mt19937 &rng,vector<float> &logits,
         const qraft_generation::TokenHistory &history) {
    if (r.sampling.temperature==0 && r.sampling.presence==0 && r.sampling.repetition==1)
        return engine.greedy(engine.logits);
    CHECK(cudaMemcpy(logits.data(),engine.logits,logits.size()*sizeof(float),cudaMemcpyDeviceToHost));
    return qraft_generation::draw(logits,r.sampling,history,rng);
}
bool toolHeadroom() {
    MEMORYSTATUSEX host{};
    host.dwLength=sizeof(host);
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    return GlobalMemoryStatusEx(&host) && host.ullAvailPhys >= (16ull<<30) && free >= (640ull<<20);
}
void error(const char *code,const string &msg) {
    std::cout<<"ERROR "<<code<<' '<<qraft_api::hex(msg)<<std::endl;
}
}
int main(int argc,char **argv) try {
    WorkerOptions o(argc,argv);
    Weights w(o.root);
    Tokenizer tok(w.a);
    DeviceModel model(w,Engine::bytes(o.cap,o.chunk),-1,false);
    prefill.reuse=true;
    Engine engine(model,o.cap,o.chunk,o.graph,false);
    vector<float> logits(248320);
    std::cout<<"READY 2 TOOL HISTORY"<<std::endl;
    Request r;
    while(qraft_api::readRequest(std::cin,r)) {
        std::optional<qraft_tool::Grammar> tool;
        if (!r.toolShape.empty()) {
            if (!toolHeadroom()) {
                error("insufficient_headroom","Insufficient free device or host memory");
                continue;
            }
            try { tool.emplace(r.toolShape); }
            catch (const std::invalid_argument &) {
                error("unsupported_tool_schema","Invalid tool grammar");
                continue;
            }
        }
        auto ids=tok.modelChat(r.messages,r.effort,r.preserving);
        int len=int(ids.size());
        if(len>o.cap || r.maxTokens>o.cap-len) {
            error("context_length_exceeded","prompt plus max_tokens exceeds worker context capacity");
            continue;
        }
        qraft_generation::report(r.effort,r.sampling);
        engine.reset();
        engine.enterPrefill();
        std::cout<<"BEGIN "<<len<<std::endl;
        for(int i=0;i<len;) {
            int b=std::min(o.chunk,len-i);
            engine.run(ids,i,b,i+b==len);
            i+=b;
        }
        engine.enterDecode();
        std::mt19937 rng(r.seed);
        qraft_generation::TokenHistory history(logits.size());
        for (int id:ids) history.addPrompt(id);
        if (tool) {
            // Only the validated final object crosses the wire. No extra EOS
            // draw, automatic retry or call execution. Reset on the next request.
            string arguments;
            int count=0;
            bool invalid=false, pressure=false;
            while (count<r.maxTokens && !tool->done()) {
                if (count) engine.run(ids,int(ids.size())-1,1,true);
                CHECK(cudaMemcpy(logits.data(),engine.logits,logits.size()*sizeof(float),cudaMemcpyDeviceToHost));
                if (!toolHeadroom()) { pressure=true; break; }
                if (!tool->mask(logits,tok.piece)) { invalid=true; break; }
                int id=qraft_generation::draw(logits,r.sampling,history,rng);
                if (!tool->push(tok.piece.at(id))) { invalid=true; break; }
                arguments+=tok.piece.at(id);
                ids.push_back(id);
                history.addGenerated(id);
                ++count;
            }
            if (pressure) error("insufficient_headroom","Device or host memory guard reached");
            else if (invalid) error("invalid_tool_call","No valid argument continuation");
            else if (!tool->done()) error("truncated_tool_call","Arguments incomplete at max_tokens");
            else {
                std::cout<<"TOKEN "<<qraft_api::hex(arguments)<<std::endl;
                std::cout<<"END tool_calls "<<count<<std::endl;
            }
            continue;
        }
        qraft_api::ReasoningOutput buffer(r.effort!="off",r.stops);
        auto emit=[](bool reasoning,const string &piece) {
            if(!piece.empty()) std::cout<<(reasoning?"REASONING ":"TOKEN ")<<qraft_api::hex(piece)<<std::endl;
        };
        auto result=qraft_api::generate(r.maxTokens,[&](int k) {
            if(k) engine.run(ids,int(ids.size())-1,1,true);
            return draw(engine,r,rng,logits,history);
        },[&](int token) {
            ids.push_back(token);
            history.addGenerated(token);
            return buffer.push(token,tok.piece.at(token),emit);
        });
        buffer.finish(emit);
        std::cout<<"END "<<(result.stopped?"stop":"length")<<' '<<result.count<<std::endl;
    }
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"qraft worker: %s\n",e.what());
    error("internal_error","native inference worker failed; see server stderr");
    return 1;
}
