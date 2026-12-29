#pragma once
#include "../src/shared_strip.cuh"

namespace shared_strip {
struct Probe {
    Tensor scalar;
    B gate,up,down;
    vector<float> reference[3], observed;

    Probe(Weights &model,Arena &a,int layer) {
        string stem="blk."+std::to_string(layer)+".ffn_";
        scalar=model.a.tensors.at(stem+"gate_inp_shexp.weight");
        require(scalar.type==F32 && scalar.rows==1 && scalar.cols==width && scalar.bytes==width*4,"scalar");
        auto raw=a.get<Byte>(2*MiB);
        auto scalarData=a.get<Byte>(scalar.bytes);
        CHECK(cudaMemcpy(scalarData,scalar.host,scalar.bytes,cudaMemcpyHostToDevice));
        scalar.gpu=scalarData;
        auto pack=[&](string name,int n,int m) {
            auto t=model.a.tensors.at(stem+name+"_shexp.weight");
            require(t.type==Q8 && t.cols==n && t.rows==m && t.bytes==size_t(n)*m/32*34,"shared Q8");
            auto dst=a.get<Byte>(t.bytes);
            CHECK(cudaMemcpy(raw,t.host,t.bytes,cudaMemcpyHostToDevice));
            packQ8<<<n*m/1024,256>>>(raw,dst,n*m/128);
            return dst;
        };
        gate=pack("gate",width,hidden);
        up=pack("up",width,hidden);
        down=pack("down",hidden,width);
    }

    // Keep the production lifetimes. The shared gate follows the last
    // ranked result, x becomes output, and up becomes the shared result.
    void finish(int arm,int window,bool check,C input,F routed,F x,F coeff,F sg) {
        F act=routed+batch*16384, other=x+panel;
        auto packed=reinterpret_cast<float4 *>(x);
        auto &ref=reference[window];
        size_t offset=0;
        if (check && !arm) ref.clear();
        auto compare=[&](C p,int n) {
            if (!check) return;
            observed.resize(n);
            CHECK(cudaMemcpy(observed.data(),p,n*4,cudaMemcpyDeviceToHost));
            if (!arm) {
                for (float f:observed) if (!std::isfinite(f)) throw std::runtime_error("missing shared output");
                ref.insert(ref.end(),observed.begin(),observed.end());
            } else require(offset+n<=ref.size() && !memcmp(ref.data()+offset,observed.data(),n*4),
                           "shared strip mismatch");
            offset+=n;
        };
        linear(nullptr,scalar,input,sg,batch);
        dim3 grid(8,batch/16,4);
        if (!arm) {
            zipPositions<4,width><<<dim3(8,batch/4),256>>>(input,packed);
            zippedPrompt<2048,4,4,16,4,3,false><<<grid,128>>>(gate,packed,act,hidden);
            zippedPrompt<2048,4,4,16,4,3,false><<<grid,128>>>(up,packed,other,hidden);
        } else {
            prompt_fold::pack<2048,2048,4><<<dim3(8,batch/4),256>>>(input,packed);
            signed_fold::signedFold<2048,4><<<grid,128>>>(gate,packed,act,hidden);
            signed_fold::signedFold<2048,4><<<grid,128>>>(up,packed,other,hidden);
        }
        compare(sg,batch);
        compare(act,matrix);
        compare(other,matrix);
        if (arm==2) {
            activatePack<<<dim3(2,batch/4),256>>>(act,other,packed);
        } else {
            swiglu<<<2*batch,256>>>(act,other);
            zipPositions<4,hidden><<<dim3(2,batch/4),256>>>(act,packed);
        }
        compare(x,matrix);
        zippedPrompt<512,4,4,16,4,3,false,128,true><<<dim3(4,batch/16,32),128>>>(down,packed,other,width);
        compare(other,panel);
        weighted<<<dim3(8,batch),256>>>(routed,coeff,other,sg,x);
        compare(x,panel);
        if (check) require(offset==ref.size() && offset==batch+3*matrix+2*panel,"shared result size");
    }
};
}
