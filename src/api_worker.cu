#include "engine.cuh"
#include "tokenizer.h"
#include "speculation.h"
#include "api_wire.h"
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
// Same special-token mechanism as Tokenizer::chat. Content is always ordinary
// BPE; user-supplied control token strings cannot inject a role boundary.
vector<int> chat(const Tokenizer &tok, const Request &r) {
    vector<int> ids;
    auto special=[&](const string &s) {
        auto it=std::find(tok.piece.begin()+248044,tok.piece.end(),s);
        require(it!=tok.piece.end(),"unknown special "+s);
        ids.push_back(int(it-tok.piece.begin()));
    };
    auto start=[&](const string &role) {
        special("<|im_start|>"); tok.encode(role+"\n",ids);
    };
    auto end=[&] { special("<|im_end|>"); tok.encode("\n",ids); };
    auto think=[&] { special("<think>"); special("</think>"); };
    start("system"); tok.encode("Reasoning effort is set to off.",ids); end();
    for(const auto &m:r.messages) {
        start(m.role=="developer"?"system":m.role);
        if(m.role=="assistant") think();
        tok.encode(m.content,ids); end();
    }
    start("assistant"); think();
    return ids;
}
int draw(Engine &engine, const Request &r, std::mt19937 &rng, vector<float> &logits) {
    if(r.temperature==0) return engine.greedy(engine.logits);
    CHECK(cudaMemcpy(logits.data(),engine.logits,logits.size()*sizeof(float),cudaMemcpyDeviceToHost));
    auto max=*std::max_element(logits.begin(),logits.end());
    require(std::isfinite(max),"invalid logit maximum");
    vector<int> order(logits.size()); std::iota(order.begin(),order.end(),0);
    if(r.topP<1) std::stable_sort(order.begin(),order.end(),[&](int a,int b){return logits[a]>logits[b];});
    vector<double> weights; weights.reserve(order.size());
    for(int i:order) weights.push_back(std::isfinite(logits[i])?std::exp((double(logits[i])-max)/r.temperature):0.);
    if(r.topP<1) {
        double cut=r.topP*std::accumulate(weights.begin(),weights.end(),0.);
        size_t n=0;
        do { cut-=weights[n++]; } while(cut>0 && n<weights.size());
        weights.resize(n);
    }
    return order[std::discrete_distribution<size_t>(weights.begin(),weights.end())(rng)];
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
    std::cout<<"READY"<<std::endl;
    Request r;
    while(qraft_api::readRequest(std::cin,r)) {
        auto ids=chat(tok,r);
        int len=int(ids.size());
        if(len>o.cap || r.maxTokens>o.cap-len) {
            error("context_length_exceeded","prompt plus max_tokens exceeds worker context capacity");
            continue;
        }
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
        qraft_api::StopBuffer buffer(r.stops);
        auto emit=[](const string &piece) { if(!piece.empty()) std::cout<<"TOKEN "<<qraft_api::hex(piece)<<std::endl; };
        bool stopped=false;
        int count=0;
        for(int k=0;k<r.maxTokens;k++) {
            if(k) engine.run(ids,int(ids.size())-1,1,true);
            int token=draw(engine,r,rng,logits);
            if(stopToken(token)) { stopped=true; break; }
            ids.push_back(token); ++count;
            if(buffer.push(tok.piece.at(token),emit)) { stopped=true; break; }
        }
        buffer.finish(emit);
        std::cout<<"END "<<(stopped?"stop":"length")<<' '<<count<<std::endl;
    }
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"qraft worker: %s\n",e.what());
    error("internal_error","native inference worker failed; see server stderr");
    return 1;
}
