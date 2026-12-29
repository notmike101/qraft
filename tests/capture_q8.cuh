#pragma once
#include <fstream>

// Private, local tensors for a counter replay. Only the diagnostic target
// includes this file. No extra device allocations or changed projection math.
namespace capture_q8 {
struct Window {
    int token = -1, layer = -1;
    bool request(int pos, int l, int j, int stop, int parts) {
        if (parts!=6) return false;
        return (pos==0 && j==150 && (l==2 || l==3)) ||
               (pos==79872 && j==144 && (l==6 || l==7)) ||
               (pos==153600 && j==108 && l==stop && stop==14);
    }
    void save(cudaStream_t s, const Tensor &w, C packed, C output) {
        require(token>=0 && layer>=0 && w.type==Q8,"invalid projection capture");
        int n = w.cols, m = w.rows;
        string path = "results/q8-samples/" + std::to_string(token) + "-" + std::to_string(layer)
                      + "-" + std::to_string(n) + "-" + std::to_string(m) + ".bin";
        require(!std::ifstream(path).good(),"existing projection sample");
        std::ofstream file(path,std::ios::binary);
        require(file.good(),"create the private results/q8-samples directory first");
        CHECK(cudaStreamSynchronize(s));
        auto write = [&](const void *p, size_t bytes) {
            vector<char> data(bytes);
            CHECK(cudaMemcpy(data.data(),p,bytes,cudaMemcpyDeviceToHost));
            file.write(data.data(),bytes);
        };
        write(w.gpu,size_t(n)*m/32*34);
        write(packed,size_t(256)*n*sizeof(float));
        write(output,size_t(256)*m*sizeof(float));
        file.close();
        require(file.good(),"projection sample write");
        fprintf(stderr,"sampled token=%d layer=%d n=%d m=%d\n",token,layer,n,m);
    }
};
}
