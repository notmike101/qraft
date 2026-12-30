// Standalone host-only replay. The reference check is outside lookup timers.
#include "ple_store.h"
#include <sstream>
struct Record {
    Byte ple[16*72];
};
int main(int argc, char **argv) try {
    require(argc == 4, "ple_probe ROOT LOG ram|ssd|mapped");
    std::ifstream log(argv[2]);
    vector<int> ids;
    string line;
    size_t prefix = 0;
    while (std::getline(log,line)) {
        if (line.find("prompt_ids ")==0 || line.find("generated_ids ")==0) {
            std::istringstream values(line);
            string type;
            values >> type;
            int v;
            while (values >> v) {
                require(v>=0 && v<248320, "token bounds");
                ids.push_back(v);
            }
            if (type=="prompt_ids") prefix = ids.size();
            else break;
        }
    }
    require(prefix>0 && ids.size()>prefix && ids.size()<=262144, "missing trace");
    Weights w(argv[1]);
    using Clock = std::chrono::steady_clock;
    vector<Record> out(ids.size());
    auto seconds = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); };
    auto t = Clock::now();
    PleStore store(w,argv[1],argv[3]);
    fprintf(stderr, "setup_ms=%.4f\n",1000*seconds(t));
    store.report("setup");
    auto replay = [&](int i, int n) {
        if (store.direct()) store.gather(ids,i,n,out.data()+i);
        else for (int p=i; p<i+n; ++p) {
            auto rows = w.hash(ids[p], p ? ids[p-1] : 248044, p>1 ? ids[p-2] : 248044);
            for (int j=0; j<16; ++j)
                memcpy(out[p].ple+72*j,store.data()+72ull*rows[j],72);
        }
    };
    for (int pass=0; pass<2; ++pass) {
        t = Clock::now();
        replay(0,int(prefix));
        double pre = seconds(t);
        store.report("prefix");
        t = Clock::now();
        for (size_t i=prefix; i<ids.size(); ++i) replay(int(i),1);
        double decode = seconds(t);
        store.report("scalar");
        for (size_t i=0; i<ids.size(); ++i) {
            auto rows = w.hash(ids[i],i ? ids[i-1] : 248044,i>1 ? ids[i-2] : 248044);
            for (int j=0; j<16; ++j)
                require(!memcmp(out[i].ple+72*j,w.table->host+72ull*rows[j],72), "byte mismatch");
        }
        fprintf(stderr, "pass=%d prefix=%zu prefix_ms=%.6f scalar=%zu scalar_ms=%.6f exact=%zu\n",
                pass,prefix,pre*1000,ids.size()-prefix,decode*1000,ids.size()*sizeof(Record));
        store.report("reference");
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "error=%s\n",e.what());
    return 1;
}
