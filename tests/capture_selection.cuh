#pragma once
#include <fstream>

// Diagnostics only. The input-dependent selections must stay local.
namespace capture_selection {
struct Window {
    int token = -1, layer = -1;
    bool request(int pos, int l, int j, int stop, int parts) const {
        if (parts!=6 || stop!=14 || (l!=stop && l%4!=3)) return false;
#ifdef QRAFT_CAPTURE_INDEX
        return (l==3 || l==stop) && ((pos==0 && j==150) || (pos==79872 && j==144) ||
                                     (pos==153600 && j==144));
#else
        return (pos==0 && (j==12 || j==150 || j==300)) ||
               (pos==79872 && (j==12 || j==144 || j==270)) ||
               (pos==153600 && (j==6 || j==84 || j==144));
#endif
    }
#ifdef QRAFT_CAPTURE_INDEX
    void index(cudaStream_t s, const Input *in, C query, const half *keys, C scores, const int *ids,
               int stride, int b, int cache) const {
        require(b==256 && token>=2051 && layer==4*cache+3 && stride==50240,"unexpected index sample");
        CHECK(cudaStreamSynchronize(s));
        vector<Input> rows(b);
        CHECK(cudaMemcpy(rows.data(),in,b*sizeof(Input),cudaMemcpyDeviceToHost));
        string path = "results/index98/" + std::to_string(token) + "-" + std::to_string(layer) + ".bin";
        require(!std::ifstream(path).good(),"existing index sample");
        std::ofstream file(path,std::ios::binary);
        auto copy = [&](const void *p,size_t bytes) {
            vector<char> buf(bytes);
            CHECK(cudaMemcpy(buf.data(),p,bytes,cudaMemcpyDeviceToHost));
            file.write(buf.data(),bytes);
        };
        copy(query,b*512*sizeof(float));
        copy(keys,(token+b)/4*128*sizeof(half));
        copy(ids,b*512*sizeof(int));
        vector<float> data(size_t(b)*stride);
        CHECK(cudaMemcpy(data.data(),scores,data.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for (int i=0;i<b;i++) {
            require(rows[i].pos==token+i,"unexpected index position");
            file.write(reinterpret_cast<const char *>(data.data()+i*stride),(token+i+1)/4*sizeof(float));
        }
        file.close();
        require(file.good(),"index sample write");
        fprintf(stderr,"index token=%d layer=%d\n",token,layer);
    }
#endif
    void save(cudaStream_t s, const Input *in, const int *ids, int b, int cache) const {
        require(b==256 && token>=2051 && layer==4*cache+3,"unexpected sparse sample");
        vector<Input> queries(b);
        vector<int> blocks(b*512);
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaMemcpy(queries.data(),in,b*sizeof(Input),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(blocks.data(),ids,blocks.size()*sizeof(int),cudaMemcpyDeviceToHost));
        vector<int> seen((token+b)/4,-1);
        for (int i=0;i<b;i++) {
            require(queries[i].pos==token+i,"wrong input position");
            for (int j=0;j<512;j++) {
                int k = blocks[i*512+j];
                require(k>=0 && k<(token+i+1)/4 && seen[k]!=i,"invalid selected block");
                seen[k] = i;
            }
        }
        string path = "results/selection93/" + std::to_string(token) + "-" + std::to_string(layer) + ".bin";
        require(!std::ifstream(path).good(),"existing selection sample");
        std::ofstream file(path,std::ios::binary);
        file.write(reinterpret_cast<const char *>(blocks.data()),blocks.size()*sizeof(int));
        file.close();
        require(file.good(),"selection sample write");
        fprintf(stderr,"selection token=%d layer=%d\n",token,layer);
    }
};
}
