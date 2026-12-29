#pragma once
#include "../src/index_panel.cuh"
#ifdef QRAFT_SHORT_LIST
#include "../src/short_list.cuh"
#endif
#include <fstream>

namespace {
constexpr int batch=256, width=512, guard=64, count=batch*width;
struct Panel {
    int token, layer, stride=50240;
    Input *in=nullptr;
    float *query=nullptr, *scores=nullptr;
    Cache cache{};
    int *ids=nullptr;
#ifdef QRAFT_SHORT_LIST
    short_list::Status *status=nullptr;
#endif
    ~Panel() {
#ifdef QRAFT_SHORT_LIST
        cudaFree(status);
#endif
        cudaFree(in);
        cudaFree(query);
        cudaFree(cache.index);
        cudaFree(scores);
        cudaFree(ids);
    }

    template<int K,int T> void score() const {
        indexPanel<16,K,T,0,1><<<dim3(16,batch/T),128>>>(in,query,cache,scores,stride,batch);
    }
    void launch(int arm) const {
#ifdef QRAFT_SHORT_LIST
        score<2,2>();
        if (!arm) {
            parallelSelect<512><<<batch,512>>>(in,scores,stride,ids);
            return;
        }
        if (arm==1)
            short_list::compact<1><<<batch,512>>>(in,scores,stride,ids,status);
        else if (arm==2)
            short_list::compact<2><<<batch,512>>>(in,scores,stride,ids,status);
        else
            short_list::compact<3><<<batch,512>>>(in,scores,stride,ids,status);
        parallelSelect<256><<<batch,256>>>(in,scores,stride,ids,status);
#else
        switch (arm) {
            case 0: score<2,2>(); break;
            case 1: score<1,4>(); break;
            case 2: score<2,4>(); break;
            case 3: score<4,2>(); break;
        }
        parallelSelect<512><<<batch,512>>>(in,scores,stride,ids);
#endif
    }
    void prepare() {
        const int size=batch*stride+guard;
#ifdef QRAFT_SHORT_LIST
        require(stride<=65536 && (token+batch)/4<=stride,"score row too long");
        CHECK(cudaMalloc(&status,batch*sizeof(short_list::Status)));
#endif
        CHECK(cudaMalloc(&in,batch*sizeof(Input)));
        CHECK(cudaMalloc(&query,count*sizeof(float)));
        CHECK(cudaMalloc(&cache.index,(token+batch)/4*128*sizeof(half)));
        CHECK(cudaMalloc(&scores,size*sizeof(float)));
        CHECK(cudaMalloc(&ids,(count+guard)*sizeof(int)));
        vector<Input> rows(batch);
        vector<float> q(count);
        vector<half> keys((token+batch)/4*128);
        vector<int> wanted(count+guard,-1), got(count+guard);
        vector<float> ref(size), actual(size);
        memset(ref.data(),255,size*sizeof(float));
        for (int i=0;i<batch;i++) rows[i].pos=token+i;
        if (layer>=0) {
            string path="results/index98/"+std::to_string(token)+"-"+std::to_string(layer)+".bin";
            std::ifstream file(path,std::ios::binary);
            auto read=[&](auto *p,size_t n) {
                file.read(reinterpret_cast<char *>(p),n*sizeof(*p));
                require(file.good(),"truncated sample");
            };
            read(q.data(),q.size());
            read(keys.data(),keys.size());
            read(wanted.data(),count);
            for (int i=0;i<batch;i++) read(ref.data()+i*stride,(token+i+1)/4);
            require(file.peek()==EOF,"extra bytes");
        } else {
            // Zero queries yield exact ties. Include rows that must stay untouched.
            memset(keys.data(),0,keys.size()*sizeof(half));
            for (int i=0;i<batch;i++) {
                int n=(token+i+1)/4;
                if (n<=width) continue;
                memset(ref.data()+i*stride,0,n*sizeof(float));
                for (int j=0;j<width;j++) wanted[i*width+j]=j;
            }
        }
        CHECK(cudaMemcpy(in,rows.data(),batch*sizeof(Input),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(query,q.data(),count*sizeof(float),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(cache.index,keys.data(),keys.size()*sizeof(half),cudaMemcpyHostToDevice));
        for (int arm=0;arm<4;arm++) {
            CHECK(cudaMemset(scores,255,size*sizeof(float)));
            CHECK(cudaMemset(ids,255,(count+guard)*sizeof(int)));
            launch(arm);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(actual.data(),scores,size*sizeof(float),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(got.data(),ids,(count+guard)*sizeof(int),cudaMemcpyDeviceToHost));
            require(!memcmp(ref.data(),actual.data(),size*sizeof(float)),"score or fence mismatch");
#ifdef QRAFT_SHORT_LIST
            if (arm) {
                vector<short_list::Status> counts(batch);
                CHECK(cudaMemcpy(counts.data(),status,batch*sizeof(short_list::Status),cudaMemcpyDeviceToHost));
                for (int j=0;j<batch;++j) {
                    int n = (token+j+1)/4;
                    if (n<=512) continue;
                    if (layer<0)
                        require(counts[j].count==n,"all equal fallback");
                    else
                        require(counts[j].count>=512 && counts[j].count<=1024,"unexpected filter size");
                }
            }
#endif
            require(wanted==got,"selected block or fence mismatch");
        }
    }
};
}
