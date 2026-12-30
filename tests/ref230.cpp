// Independent b12973 forward pass. No Qraft model kernels or verifier.
// Compare two tokenizers before sampling, including the exact template boundaries.
#include "../src/tokenizer.h"
#include "llama.h"
#include <filesystem>
#include <numeric>
#include <random>
#include <chrono>
#include <sstream>
#include <cmath>
#include <iomanip>

static string readFile(const string &p) {
    std::ifstream f(p,std::ios::binary);
    require(f.good(),"missing input "+p);
    return string(std::istreambuf_iterator<char>(f),{});
}
static vector<vector<int>> lines(const string &p,const string &key) {
    std::ifstream f(p);
    vector<vector<int>> result;
    string line;
    while (getline(f,line)) if (line.rfind(key+" ",0)==0) {
        std::istringstream s(line.substr(key.size()+1));
        result.emplace_back();
        for (int id;s>>id;) result.back().push_back(id);
    }
    return result;
}
static HMODULE dll(const string &root,const char *name) {
    auto h=LoadLibraryExA((root+"\\"+name).c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
    require(h!=nullptr,"load "+string(name)+" "+std::to_string(GetLastError()));
    return h;
}
template<typename F> F api(HMODULE module,const char *symbol) {
    auto p=GetProcAddress(module,symbol);
    require(p!=nullptr,symbol);
    return reinterpret_cast<F>(p);
}
#define BIND(lib,name) auto call_##name=api<decltype(&name)>(lib,#name)
int main(int argc,char **argv) try {
    require(argc>=7 && argc<=9,"ref230 RUNTIME MODEL INPUT_DIR RUN MODE OUTPUT_DIR [BATCH [SECOND_SHARD]]");
    int batchSize=argc>=8 ? std::stoi(argv[7]) : 256;
    require(batchSize==256 || batchSize==1024 || batchSize==2048,"batch size");
    string runtime=argv[1],model=argv[2],root=string(argv[3])+"/",run=argv[4],mode=argv[5],out=string(argv[6])+"/";
    bool fixed=mode=="fixed",handoff=mode=="handoff",bound=mode=="bound";
    const bool mail=mode=="mail";
    require(fixed || handoff || bound || mail || mode=="review" || mode=="tokens","mode");
    require(SetDllDirectoryA(runtime.c_str()),"DLL search");
    auto gg=dll(runtime,"ggml.dll"), ll=dll(runtime,"llama.dll");
    BIND(gg,ggml_backend_load_all_from_path);
    BIND(gg,ggml_backend_dev_by_type);
    auto base=dll(runtime,"ggml-base.dll");
    BIND(base,ggml_backend_dev_buffer_type);
    BIND(base,ggml_backend_dev_memory);
    BIND(ll,llama_backend_init);
    BIND(ll,llama_backend_free);
    BIND(ll,llama_model_default_params);
    BIND(ll,llama_context_default_params);
    BIND(ll,llama_model_load_from_file);
    BIND(ll,llama_model_free);
    BIND(ll,llama_model_get_vocab);
    BIND(ll,llama_vocab_n_tokens);
    BIND(ll,llama_tokenize);
    BIND(ll,llama_token_to_piece);
    BIND(ll,llama_init_from_model);
    BIND(ll,llama_free);
    BIND(ll,llama_batch_get_one);
    BIND(ll,llama_decode);
    BIND(ll,llama_get_logits_ith);
    call_ggml_backend_load_all_from_path(runtime.c_str());
    call_llama_backend_init();
    auto cpu=call_ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto gpu=call_ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    require(cpu && gpu,"missing backend");
    size_t minFree=SIZE_MAX;
    auto guard=[&](size_t floor=640) {
        size_t free,total;
        call_ggml_backend_dev_memory(gpu,&free,&total);
        minFree=std::min(minFree,free);
        MEMORYSTATUSEX ram{};ram.dwLength=sizeof(ram);
        require(GlobalMemoryStatusEx(&ram)&&ram.ullAvailPhys>=(16ull<<30),"host guard");
        require(free>=floor*1048576,"GPU guard");
    };
    guard(23000);
    auto mp=call_llama_model_default_params();
    auto host=call_ggml_backend_dev_buffer_type(cpu);
    llama_model_tensor_buft_override ov[]={{"per_layer_token_embd",host},{"ffn_.*_exps",host},{nullptr,nullptr}};
    mp.n_gpu_layers=99;
    mp.tensor_buft_overrides=ov;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    mp.vocab_only=mode=="tokens";
    llama_model *m=nullptr;
    if (argc==9) {
        BIND(ll,llama_model_load_from_splits);
        const char *paths[]={model.c_str(),argv[8]};
        m=call_llama_model_load_from_splits(paths,2,mp);
    } else m=call_llama_model_load_from_file(model.c_str(),mp);
    require(m,"model");
    const auto vocab=call_llama_model_get_vocab(m);
    constexpr int N=248320;
    require(call_llama_vocab_n_tokens(vocab)==N,"vocab");
    GGUF source(model);
    Tokenizer q(source);
    vector<int> ids,ref;
    auto encode=[&](const string &s,bool special=false){
        if(s.empty()) return;
        vector<int> block(s.size()+16);
        int n=call_llama_tokenize(vocab,s.data(),int(s.size()),block.data(),int(block.size()),false,special);
        require(n>0 && (!special || n==1),"tokenization");
        ref.insert(ref.end(),block.begin(),block.begin()+n);
    };
    auto compare=[&](string label) {
        auto match=std::mismatch(ids.begin(),ids.end(),ref.begin(),ref.end());
        std::cerr<<"tokens "<<label<<" qraft="<<ids.size()<<" llama="<<ref.size()<<" matched="<<(match.first-ids.begin())<<"\n";
        require(ids==ref,"tokenizer mismatch");
    };
    auto chat=[&](string file,bool first=false){
        string s=readFile(root+file+".txt");
        auto block=q.chat(s,!first);
        ids.insert(ids.end(),block.begin(),block.end());
        if (first) {
            encode("<|im_start|>",true);
            encode("system\nReasoning effort is set to off.");
        }
        encode("<|im_end|>",true); encode("\n"); encode("<|im_start|>",true);
        encode("user\n"); encode(s); encode("<|im_end|>",true); encode("\n"); encode("<|im_start|>",true);
        encode("assistant\n"); encode("<think>",true); encode("</think>",true);
        compare(file);
    };
    auto history=lines(run+"/log.txt","generated_ids");
    if(fixed){
        ids=lines(run+"/log.txt","prompt_ids").at(0);
        require(ids.size()==150000 && history.size()==6,"fixed fixture");
        // Fixed input was logged directly by the target. Check every ID's
        // byte representation, including specials, against the second runtime.
        for (int id:ids) {
            char buf[8192];
            int n=call_llama_token_to_piece(vocab,id,buf,sizeof(buf),0,true);
            require(n>=0 && string(buf,n)==q.piece.at(id),"fixed piece mismatch");
        }
        ref=ids;
        compare("fixed");
    } else {
        chat("turn-0",true);
        for(int i=0;i<(mail?10:7);++i) {
            string k=std::to_string(i),s=readFile(root+"action-"+k+".txt");
            q.encode(s,ids);encode(s);chat("result-"+k);
        }
        require(ids.size()==(mail?195398:192574) && history.size()==4,"opening");
        if(handoff || bound) {
            // Force only past visible IDs, then append the exact tool returns.
            // The EOS marker is contributed by the next chat boundary.
            for(int t=0;t<(bound?2:3);++t) {
                for (auto id:history[t]) {
                    require(id>=0 && id<N && id!=248046 && id!=248044,"history token");
                    ids.push_back(id);
                    ref.push_back(id);
                }
                chat("turn-"+std::to_string(t+1));
            }
            // Q5_K_M can stop earlier on preceding turns. Use the exact
            // occupied prefix recorded by this native run, including the
            // pending last token if the previous turn stopped at its cap.
            std::istringstream log(readFile(run+"/log.txt"));
            string line;
            vector<size_t> prefixes;
            while (getline(log,line)) {
                if (line.rfind("cached=",0)!=0) continue;
                auto split=line.find(" evaluated=");
                require(split!=string::npos,"review prefix fields");
                prefixes.push_back(std::stoull(line.substr(7,split-7))+
                                   std::stoull(line.substr(split+11)));
            }
            require(prefixes.size()==4 && prefixes[0]==192574 &&
                    ids.size()==prefixes[bound?2:3],"review history size");
        }
    }
    if(mode=="tokens") return 0;
    auto cp=call_llama_context_default_params();
    cp.n_ctx=fixed?150512:200960;
    cp.n_batch=cp.n_ubatch=batchSize;
    cp.n_threads=cp.n_threads_batch=10;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    cp.moe_cache_size=(batchSize==256 ? 10496ull : 8192ull)<<20;
    cp.moe_cache_cpu_share=0;
    auto ctx=call_llama_init_from_model(m,cp);
    require(ctx,"context");
    guard();
    int pos=0;
    auto start=std::chrono::steady_clock::now();
    auto elapsed=[&]{return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
    auto eval=[&](int *data,int n) {
        while(n) {
            int count=std::min(n,batchSize);
            auto batch=call_llama_batch_get_one(data,count);
            require(call_llama_decode(ctx,batch)==0,"decode");
            pos+=count;data+=count;n-=count;
            if(pos%4096==0 || !n) {
                guard();
                if(count>1) std::cerr<<"prefill pos="<<pos<<" seconds="<<elapsed()<<" min_free="<<minFree<<"\n";
            }
        }
    };
    eval(ids.data(),int(ids.size()));
    int turn=bound?2:((fixed || handoff)?3:0);
    std::mt19937 rng(16+turn);
    std::ofstream draws(out+"draws.csv");
    draws<<"step,top1,reference,qraft,top1_logit,chosen_logit,qraft_logit,k,elapsed_s\n";
    std::ofstream answer(out+"answer.txt",std::ios::binary);
    int extra=-1;
    if (auto s=std::getenv("QRAFT_AUDIT_STEP")) {
        extra=std::stoi(s);
        require(extra>0 && !std::filesystem::exists(out+"step.f32"),"invalid extra row");
    }
    for(int step=0;step<(fixed?512:1536);++step) {
        auto scores=call_llama_get_logits_ith(ctx,-1);
        require(scores,"logits");
        vector<int> rank(N);std::iota(rank.begin(),rank.end(),0);
        std::partial_sort(rank.begin(),rank.begin()+20,rank.end(),[&](int a,int b){return scores[a]>scores[b];});
        vector<double> p;
        for(int i=0;i<20;++i) p.push_back(std::exp(double(scores[rank[i]]-scores[rank[0]])));
        double residual=.95*std::accumulate(p.begin(),p.end(),0.);
        int k=0;
        while(k<20 && residual>0) residual-=p[k++];
        require(k>0 && std::isfinite(scores[rank[0]]),"finite logits");
        int token=rank[std::discrete_distribution<int>(p.begin(),p.begin()+k)(rng)];
        int target=step<int(history[turn].size())?history[turn][step]:-1;
        draws<<step<<","<<rank[0]<<","<<token<<","<<target<<","<<std::setprecision(9)<<scores[rank[0]]<<","
             <<scores[token]<<","<<(target>=0?scores[target]:0)<<","<<k<<","<<elapsed()<<std::endl;
        if(!step || step==extra) {
            std::ofstream capture(out+(step?"step.f32":"first.f32"),std::ios::binary);
            capture.write((char*)scores,N*sizeof(float));
            require(capture.good(),"logit row");
        }
        if(token==248044 || token==248046) break;
        char buf[8192];
        int n=call_llama_token_to_piece(vocab,token,buf,sizeof(buf),0,true);
        require(n>=0 && string(buf,n)==q.piece.at(token),"byte mismatch");
        answer.write(buf,n);answer.flush();
        eval(&token,1);
    }
    std::cerr<<"done pos="<<pos<<" elapsed="<<elapsed()<<" min_free="<<minFree<<"\n";
    call_llama_free(ctx);
    call_llama_model_free(m);
    call_llama_backend_free();
    return 0;
} catch(const std::exception &e) {
    std::cerr<<"error "<<e.what()<<std::endl;
    return 1;
}
