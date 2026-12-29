#pragma once
#include <fstream>

// Diagnostics only. The input-dependent selections must stay local.
namespace capture_selection {
struct Window {
    int token = -1, layer = -1;
    bool request(int pos, int l, int j, int stop, int parts) const {
        if (parts!=6 || stop!=14 || (l!=stop && l%4!=3)) return false;
        return (pos==0 && (j==12 || j==150 || j==300)) ||
               (pos==79872 && (j==12 || j==144 || j==270)) ||
               (pos==153600 && (j==6 || j==84 || j==144));
    }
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
