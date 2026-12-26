#include "../src/dflash.cuh"
#include <filesystem>
int main(int argc,char **argv) try {
    bool profile=argc==2 && string(argv[1])=="--profile";
    bool window=argc>=2 && string(argv[1])=="--tensor-window";
    if(window) profile=argc==3 && string(argv[2])=="--profile";
    require(profile || (window && argc==2) || argc==1,"[--tensor-window] [--profile]");
    const string root="results/v4-mixed-taps";
    std::ifstream file(root+"/log.txt");
    vector<int> prompt;
    string line;
    while(std::getline(file,line)) {
        if(line.rfind("prompt_ids ",0)!=0) continue;
        std::istringstream row(line.substr(11));
        for(int token;row>>token;) prompt.push_back(token);
        break;
    }
    require(prompt.size()==150000,"prompt missing");
    Weights model("C:/models/Qwen4-35B-A3B");
    proposal::Probe probe(model,root,65536,&prompt);
    probe.groupedScores=true;
    probe.splitAttention=true;
    vector<vector<int>> samples;
    while(std::getline(file,line)) {
        if(line.rfind("generated_ids ",0)!=0) continue;
        std::istringstream row(line.substr(14));
        samples.emplace_back();
        for(int token;row>>token;) samples.back().push_back(token);
    }
    require(samples.size()==6,"sample count");
    // Compare real logits before and after the in-place transformation.
    // Use eager execution throughout so no recorded graph sees stale layouts.
    auto snapshot=[&](int seed,int pos) {
        probe.next(samples[seed][pos],pos,nullptr,1,1);
        vector<float> result(7*65536);
        CHECK(cudaMemcpy(result.data(),probe.logits,result.size()*4,cudaMemcpyDeviceToHost));
        return result;
    };
    vector<vector<float>> before;
    if(window) probe.packTiles();
    if(!profile) for(int seed=0;seed<6;seed++) {
        probe.history(seed,int(samples[seed].size()));
        for(int pos:{0,32,101,209}) before.push_back(snapshot(seed,pos));
    }
    if(window) probe.tensorWindow=true;
    else probe.packTiles();
    if(profile) {
        probe.history(0,int(samples[0].size()));
        snapshot(0,32);
        CHECK(cudaProfilerStart());
        snapshot(0,32);
        CHECK(cudaProfilerStop());
        return 0;
    }
    size_t count=0,checks=0;
    double delta=0,energy=0,maxError=0;
    for(int seed=0;seed<6;seed++) {
        probe.history(seed,int(samples[seed].size()));
        for(int pos:{0,32,101,209}) {
            auto out=snapshot(seed,pos);
            auto &ref=before[count++];
            for(size_t j=0;j<out.size();j++) {
                require(std::isfinite(out[j]) && std::isfinite(ref[j]),"non-finite logit");
                double d=double(out[j])-ref[j];
                maxError=std::max(maxError,std::abs(d));
                delta+=d*d;
                energy+=double(ref[j])*ref[j];
                ++checks;
            }
            require(out==snapshot(seed,pos),"nonrepeatable logits");
        }
    }
    printf("draft_snapshots=%zu logits=%zu max_abs=%.9f rel_l2=%.9f repeat=exact\n",
           count,checks,maxError,sqrt(delta/energy));
    if(window) require(sqrt(delta/energy)<.01,"proposal attention error");
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
