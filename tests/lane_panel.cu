#include "../src/engine.cuh"
#include <cuda_profiler_api.h>
#include "../src/lane_panel.cuh"
#include <random>
#include <array>

// Measure the old sequence as one operation, including every input pack.
// The four copies keep the entire weight group larger than L2.
template<bool QSA, int T>
void test(Weights &model, bool profile) {
    constexpr int M = QSA ? 8192 : 12288, S = QSA ? 512 : 64;
    constexpr int width = M + (QSA ? 2 : 1)*S;
    Arena mem;
    mem.alloc(300*MiB);
    auto tmp = mem.get<Byte>(32*MiB);
    F x = mem.get<float>(T*2048), y = mem.get<float>(T*width);
    float4 *buf = mem.get<float4>(T*2048/4);
    std::mt19937 rng(19279 + T);
    vector<float> h(T*2048), gold(T*width), result(T*width);
    for(auto &v:h) v=(int(rng()%98768)-49384)/32001.f;
    CHECK(cudaMemcpy(x,h.data(),h.size()*4,cudaMemcpyHostToDevice));
    Tensor weight[4][3]={}, lane[4][3]={};
    auto get = [&](int index, const char *key, int rows) {
        auto t=model.a.tensors.at(string(QSA?"blk.3.":"blk.0.")+key+".weight");
        require(t.cols==2048 && t.rows==rows && t.type==Q8, "group shape");
        CHECK(cudaMemcpy(tmp,t.host,t.bytes,cudaMemcpyHostToDevice));
        for (int i=0;i<4;i++) {
            auto packed=mem.get<Byte>(t.bytes);
            packQ8<<<rows*2,256>>>(tmp,packed,rows*16);
            t.gpu=packed;
            weight[i][index]=t;
            auto newLayout=mem.get<Byte>(t.bytes);
            laneQ8<<<rows,128>>>(packed,newLayout,rows*16);
            CHECK(cudaMemcpy(newLayout+rows*2048,packed+rows*2048,rows*128,cudaMemcpyDeviceToDevice));
            lane[i][index]=t;
            lane[i][index].gpu=newLayout;
        }
    };
    get(0,QSA?"attn_q":"attn_qkv_gate",M);
    get(1,QSA?"attn_k":"ssm_beta_alpha",S);
    if constexpr(QSA) get(2,"attn_v",S);
    prefill.packed=prefill.panels=true;
    prefill.verifyScratch=buf;
    auto run = [&](int id,int i) {
        auto a=id?lane[i%4]:weight[i%4];
        JointInputs p{a[0].gpu,a[1].gpu,a[2].gpu,y,y+M*T,QSA ? y+(M+S)*T : nullptr};
        switch(id){
            case 0:
                if constexpr(T==1) {
                    if constexpr(QSA)
                        qkvProjection<1><<<2304,128>>>(p.main,p.side,p.value,x,p.out,p.aux,p.v);
                    else gdnInput<<<3088,128>>>(p.main,p.side,x,p.out,p.aux);
                } else projectTogether<QSA>(nullptr,p,x,T,buf);
                break;
#define ARM(A,R,U,D,B) case A: runLanePanel<QSA,T,R,U,D,B>(nullptr,p,x,buf); break
            ARM(1,1,1,1,128);
            ARM(2,1,2,1,128);
            ARM(3,1,4,1,128);
            ARM(4,2,1,1,64);
            ARM(5,2,1,1,128);
            ARM(6,2,1,0,128);
            ARM(7,2,2,1,128);
            ARM(8,4,1,1,64);
            ARM(9,4,1,0,64);
            ARM(10,4,1,1,128);
#undef ARM
        }
    };
    run(0,0);
    CHECK(cudaMemcpy(gold.data(),y,gold.size()*4,cudaMemcpyDeviceToHost));
    for(auto v:gold) require(std::isfinite(v),"nonfinite reference");
    if(profile) {
        CHECK(cudaProfilerStart());
        run(0,1);
        run(5,2);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for(int pass=0;pass<8;pass++) for(int n=0;n<=10;n++){
        int arm=pass%2?10-n:n;
        CHECK(cudaMemset(y,255,gold.size()*4));
        run(arm,n);
        CHECK(cudaMemcpy(result.data(),y,gold.size()*4,cudaMemcpyDeviceToHost));
        require(!memcmp(result.data(),gold.data(),gold.size()*4),"joint panel changed output");
        CHECK(cudaEventRecord(start));
        for(int r=0;r<32;r++) run(arm,r);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,start,stop));
        printf("qsa=%d width=%d exact=%d pass=%d arm=%d us=%.5f\n",QSA,T,width*T,pass,arm,1000*ms/32);
    }
    fflush(stdout);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}
int main(int argc,char **) try {
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>20000ull*MiB,"busy GPU");
    Weights model("C:/models/Qwen4-35B-A3B");
    if(argc>1){test<false,6>(model,true);return 0;}
#define WIDTH(T) test<false,T>(model,false); test<true,T>(model,false)
    WIDTH(1); WIDTH(2); WIDTH(3); WIDTH(4); WIDTH(6); WIDTH(8);
#undef WIDTH
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}

