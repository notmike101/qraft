#pragma once
#include "../src/engine.cuh"

namespace packed_norm {
struct WeightsView { B down, up; C norm; };

template<int count>
inline void loadMixers(Weights &model, Arena &arena, WeightsView (&w)[count], bool ffnOnly, bool attentionOnly=false) {
    require(!(ffnOnly && attentionOnly), "ambiguous mixer weights");
    static_assert(count==4);
    auto raw = arena.get<Byte>(3*MiB);
    for (int j=0;j<count;++j) {
        string prefix = "blk."+std::to_string(j*13)+((ffnOnly || (!attentionOnly && j%2)) ? ".hc_ffn_" : ".hc_attn_");
        auto weight = [&](string key,int n,int m) {
            auto t = model.a.tensors.at(prefix+key+".weight");
            require(t.type==Q8 && t.rows==m && t.cols==n && t.bytes==size_t(n*m/32)*34,"Q8 shape");
            auto dst = arena.get<Byte>(t.bytes);
            CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
            packQ8<<<n*m/1024,256>>>(raw,dst,n*m/128);
            return dst;
        };
        auto t = model.a.tensors.at(prefix+"norm.weight");
        require(t.bytes==features*4 && t.type==F32,"norm shape");
        F f = arena.get<float>(features);
        CHECK(cudaMemcpy(f,t.host,t.bytes,cudaMemcpyHostToDevice));
        w[j] = {weight("down_inject",8192,260),weight("up",256,8192),f};
    }
}
}
