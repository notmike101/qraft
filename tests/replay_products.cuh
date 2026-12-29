#pragma once
#include "../src/engine.cuh"
#include <cuda_profiler_api.h>
#include <fstream>

namespace replay {
struct Product {
    int token, layer, n, m;
    B w;
    float4 *x;
    F y;
    vector<float> ref;

    void load(Arena &a) {
        string path = "results/q8-samples/" + std::to_string(token) + "-" + std::to_string(layer)
                      + "-" + std::to_string(n) + "-" + std::to_string(m) + ".bin";
        std::ifstream f(path,std::ios::binary);
        require(f.good(),"missing private Q8 sample");
        auto get = [&](size_t size) {
            vector<char> raw(size);
            f.read(raw.data(),size);
            require(f.good(),"short sample");
            auto p = a.get<Byte>(size);
            CHECK(cudaMemcpy(p,raw.data(),size,cudaMemcpyHostToDevice));
            return p;
        };
        w = get(size_t(n)*m/32*34);
        x = reinterpret_cast<float4 *>(get(256*n*sizeof(float)));
        ref.resize(256*m);
        f.read(reinterpret_cast<char *>(ref.data()),ref.size()*sizeof(float));
        require(f.good() && f.peek()==EOF,"wrong sample length");
        for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("bad reference");
        y = a.get<float>(ref.size()+64);
    }

    void launch() const {
        dim3 grid(4,16,m/64);
        if (n==2048)
            zippedPrompt<2048,4,4,16,4,3,false><<<grid,128>>>(w,x,y,m);
        else
            zippedPrompt<4096,4,4,16,4,3,false><<<grid,128>>>(w,x,y,m);
    }

    void check(bool print = true) const {
        vector<float> output(ref.size()+64);
        CHECK(cudaMemcpy(output.data(),y,output.size()*sizeof(float),cudaMemcpyDeviceToHost));
        require(!memcmp(output.data(),ref.data(),ref.size()*sizeof(float)),"projection changed");
        for (size_t i=ref.size(); i<output.size(); ++i) {
            unsigned word;
            memcpy(&word,&output[i],4);
            require(word==~0u,"projection fence");
        }
        if (print) printf("%d,%d,%d,%d,%zu\n",token,layer,n,m,ref.size());
    }
};
inline Product cases[] = {
    {38400,2,2048,12288},{38400,2,4096,2048},{38400,3,2048,8192},
    {116736,6,2048,12288},{116736,6,4096,2048},{116736,7,2048,8192},
    {181248,14,2048,12288},{181248,14,4096,2048},{181248,15,2048,8192}
};
}
