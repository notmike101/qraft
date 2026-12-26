// Offline draft-only diagnostics. Save the conditional scores for every
// predecessor candidate. These files are never read by the live engine.
#include "../src/dflash.cuh"
#include <filesystem>

int main(int argc,char **argv) try {
    require(argc==2 && !std::filesystem::exists(argv[1]),"use a new edge file");
    const string root="results/v4-mixed-taps";
    std::ifstream input(root+"/log.txt");
    string line;
    vector<int> prompt;
    while (std::getline(input,line)) {
        if (line.rfind("prompt_ids ",0)!=0) continue;
        std::istringstream row(line.substr(11));
        for(int id;row>>id;) prompt.push_back(id);
        break;
    }
    require(prompt.size()==150000,"expected fixed prompt");
    Weights weights("C:/models/Qwen4-35B-A3B");
    proposal::Probe probe(weights,root,65536,&prompt);
    probe.splitAttention=true;
    probe.groupedScores=true;
    std::ofstream output(argv[1],std::ios::binary);
    auto write=[&](const auto &a){output.write((const char *)&a,sizeof(a));};
    int seed=0;
    while(std::getline(input,line)) {
        if(line.rfind("generated_ids ",0)!=0) continue;
        std::istringstream row(line.substr(14));
        vector<int> ids;
        for(int id;row>>id;) ids.push_back(id);
        int n=int(ids.size());
        require(n>1 && n<=512,"bad history");
        probe.history(seed,n);
        for(int pos=0;pos<n;pos++) {
            auto predicted=probe.next(ids[pos],pos,nullptr,1,2);
            auto table=probe.answer;
            int tokens[7][16], baseline[7];
            float logits[7][16],scores[7][16][16];
            for(int t=0;t<7;t++) {
                baseline[t]=predicted[t];
                for(int j=0;j<16;j++) {
                    auto candidate=table->top[t*16+j];
                    require(candidate.id>=0 && candidate.id<proposal::N,"candidate");
                    tokens[t][j]=candidate.id;
                    logits[t][j]=candidate.value;
                    for(int k=0;k<16;k++) {
                        int prev=t ? tokens[t-1][k] : ids[pos];
                        float z=candidate.value;
                        for(int r=0;r<256;r++)
                            z+=__bfloat162float(probe.pred[prev*256+r])*table->hidden[t*256+r]*
                               __bfloat162float(probe.succ[candidate.id*256+r]);
                        require(std::isfinite(z),"nonfinite score");
                        scores[t][k][j]=z;
                    }
                }
            }
            write(seed);write(pos);write(ids[pos]);write(tokens);write(baseline);
            write(logits);write(scores);
        }
        require(output.good(),"edge output");
        printf("seed=%d anchors=%d\n",seed+16,n);
        seed++;
    }
    require(seed==6,"need six streams");
    output.close();
    require(output.good(),"edge file close");
} catch (const std::exception &ex) {
    fprintf(stderr,"%s\n",ex.what());
    return 1;
}
