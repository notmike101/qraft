#pragma once

// Test-only storage for input and exact output words from selected target graphs.
// Record the copies on the projection stream, before the engine reuses scratch.
namespace capture_narrow {
struct Probe {
    static constexpr int layers[6] = {0,3,18,19,38,39};
    static constexpr int stride = 2*(2048+12288+64);
    Arena buffer;
    F data = nullptr;
    bool saved[4][2] = {};

    void init() {
        buffer.alloc(6*stride*sizeof(float));
        data = buffer.get<float>(6*stride);
    }
    void stage(cudaStream_t stream, int layer, int width, C x, C main, C side, C value = nullptr) {
        for (int i=0;i<6;i++) {
            if (layers[i]!=layer) continue;
            bool qsa = layer%4==3;
            require(data && (width==1 || width==2) && qsa==(value!=nullptr), "invalid narrow capture");
            F dst = data+i*stride;
            auto append = [&](C src,int cols) {
                CHECK(cudaMemcpyAsync(dst,src,width*cols*sizeof(float),cudaMemcpyDeviceToDevice,stream));
                dst += width*cols;
            };
            append(x,2048);
            append(main,qsa?8192:12288);
            append(side,qsa?512:64);
            if (qsa) append(value,512);
        }
    }
    void sample(cudaStream_t stream, int turn, int step, int width) {
        require(turn>=0 && turn<4,"need a four-turn review");
        if (step<100 || width>2 || saved[turn][width-1]) return;
        CHECK(cudaStreamSynchronize(stream));
        vector<float> host(6*stride);
        CHECK(cudaMemcpy(host.data(),data,host.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for (int i=0;i<6;i++) {
            int l = layers[i], n = width*(2048+(l%4==3?9216:12352));
            string path = "results/narrow158b/"+std::to_string(turn)+"-"+std::to_string(step)+"-"+
                          std::to_string(width)+"-"+std::to_string(l)+".bin";
            require(!std::ifstream(path).good(),"narrow sample already exists");
            std::ofstream out(path,std::ios::binary);
            out.write(reinterpret_cast<const char *>(host.data()+i*stride),n*sizeof(float));
            out.close();
            require(out.good(),"write narrow sample");
        }
        saved[turn][width-1] = true;
    }
};
}
