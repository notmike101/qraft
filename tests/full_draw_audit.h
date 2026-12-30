#pragma once
// Diagnostic only. Repeat the sampler on the full row with a private RNG.
// No predicted token, acceptance decision or future answer is used as input.
struct FullDrawAudit {
    std::ofstream log;
    string path;
    vector<float> full;
    int step = 0;
    explicit FullDrawAudit(int seed) {
        const char *root = std::getenv("QRAFT_AUDIT_ROOT");
        require(root && *root,"set a unique QRAFT_AUDIT_ROOT");
        path = string(root)+"/"+std::to_string(seed);
        require(!std::filesystem::exists(path+".csv") && !std::filesystem::exists(path+".f32"),
                "audit output already exists");
        log.open(path+".csv");
        require(log.good(),"audit log");
        log<<"step,top1,reference,qraft,top1_logit,chosen_logit,qraft_logit,k\n";
        full.resize(248320);
    }
    void check(Engine &engine,F row,std::mt19937 preview,int actual) {
        engine.sync();
        CHECK(cudaMemcpy(full.data(),row,full.size()*sizeof(float),cudaMemcpyDeviceToHost));
        if (step==0) {
            std::ofstream f(path+".f32",std::ios::binary);
            f.write((char *)full.data(),full.size()*sizeof(float));
            require(f.good(),"audit logits");
        }
        vector<int> rank(full.size());
        std::iota(rank.begin(),rank.end(),0);
        std::partial_sort(rank.begin(),rank.begin()+20,rank.end(),[&](int a,int b){return full[a]>full[b];});
        vector<double> p;
        for(int i=0;i<20;++i) p.push_back(std::exp(double(full[rank[i]]-full[rank[0]])));
        double remaining=.95*std::accumulate(p.begin(),p.end(),0.);
        int k=0;
        while(k<20 && remaining>0) remaining-=p[k++];
        require(k>0 && std::isfinite(full[rank[0]]),"nonfinite audit row");
        int token=rank[std::discrete_distribution<int>(p.begin(),p.begin()+k)(preview)];
        log<<step++<<","<<rank[0]<<","<<token<<","<<actual<<","<<std::setprecision(9)
           <<full[rank[0]]<<","<<full[token]<<","<<full[actual]<<","<<k<<"\n";
        require(token==actual && log.good(),"shortlist and full draw mismatch");
    }
};
