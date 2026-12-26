#include "../src/engine.cuh"
#include "../src/signed_six.cuh"
#ifdef Q4_TILE_HEAD
#include "../src/tile_head.cuh"
#endif
#include <random>
#include <cuda_profiler_api.h>
constexpr int rows=248320;
template<int T,int U=(T==1?8:T==2?4:T<=4?2:1)> void trial(B original,B packed,C x,F y,bool profile) {
    auto launch=[&](int id) {
#define RUN(I,A,M,L) case I: signedHead<A,T,M,L><<<62080,128>>>(packed,x,y); break
#ifdef Q4_MORE_HEAD
        constexpr int R=T<=4?8:4;
#endif
        switch(id) {
#ifdef Q4_TILE_HEAD
            case 0:
                if constexpr(T==1) signedHead<8,1,0,4><<<62080,128>>>(packed,x,y);
                if constexpr(T==2) signedHead<1,2,3,6><<<62080,128>>>(packed,x,y);
                if constexpr(T==3) signedHead<4,3,2,8><<<62080,128>>>(packed,x,y);
                if constexpr(T==4) wideSix<1,4,2,1,4><<<62080,128>>>(packed,x,y);
                if constexpr(T==6 || T==8) signedHead<1,T,0,1><<<62080,128>>>(packed,x,y);
                break;
#define TILE(I,R,A,M,L,O) case I: tileHead<T,R,A,M,L,O><<<62080/R,128>>>(packed,x,y); break
#ifdef Q4_MORE_HEAD
            TILE(1,4,1,0,1,0); TILE(2,4,1,2,1,0); TILE(3,4,1,2,1,1);
            TILE(4,4,1,3,1,0); TILE(5,4,1,0,1,1); TILE(6,4,2,0,1,0);
            TILE(7,2,1,0,1,0); TILE(8,2,1,2,1,0); TILE(9,2,1,0,1,1);
            TILE(10,R,1,2,2,0); TILE(11,R,1,0,2,0); TILE(12,R,1,0,2,1);
#else
            TILE(1,1,1,0,1,0); TILE(2,1,1,2,1,0); TILE(3,1,1,2,4,1);
            TILE(4,1,U,2,6,0); TILE(5,1,U,3,6,0); TILE(6,1,U,0,6,1);
            TILE(7,2,1,0,1,0); TILE(8,2,1,2,1,0); TILE(9,2,1,2,4,1);
            TILE(10,2,U,2,4,0); TILE(11,2,U,3,4,0); TILE(12,2,U,0,4,1);
#endif
#undef TILE
#else
            case 0: packedHead<U,T,(T!=1)><<<62080,128>>>(original,x,y); break;
#ifdef Q4_WIDE_SIX
#define WIDE(I,A,M,O,K) case I: wideSix<A,T,M,O,K><<<62080,128>>>(packed,x,y); break
#ifdef Q4_SIX_RELAXED
            WIDE(1,1,0,0,1); WIDE(2,1,2,0,1); WIDE(3,1,3,0,1);
            WIDE(4,2,0,0,1); WIDE(5,2,2,0,1); WIDE(6,2,3,0,1);
            RUN(7,1,0,1); RUN(8,1,2,1); RUN(9,1,3,1);
            RUN(10,2,0,1); RUN(11,2,2,1); RUN(12,2,3,1);
#else
            WIDE(1,1,0,0,4); WIDE(2,1,2,0,4); WIDE(3,1,3,0,4);
            WIDE(4,1,0,1,4); WIDE(5,1,2,1,4); WIDE(6,1,3,1,4);
            WIDE(7,1,0,2,4); WIDE(8,1,2,2,4); WIDE(9,1,3,2,4);
            WIDE(10,2,0,0,4); WIDE(11,2,2,1,5); WIDE(12,2,3,0,5);
#endif
#undef WIDE
#else
            RUN(1,U,0,4); RUN(2,U,1,4); RUN(3,U,2,4); RUN(4,U,3,4);
            RUN(5,1,3,6); RUN(6,2,3,6); RUN(7,4,3,6);
            RUN(8,1,2,8); RUN(9,2,2,8); RUN(10,4,2,8);
            RUN(11,2,3,8); RUN(12,4,3,8);
#endif
#endif
        }
#undef RUN
    };
    vector<float> ref(T*rows),got(T*rows);
    for(int i=0;i<=12;i++) {
        CHECK(cudaMemset(y,255,got.size()*4));
        launch(i);
        CHECK(cudaMemcpy(got.data(),y,got.size()*4,cudaMemcpyDeviceToHost));
        if(!i) {
            ref=got;
            for(float v:ref) require(std::isfinite(v),"non-finite");
        }
        require(!memcmp(got.data(),ref.data(),got.size()*4),"output mismatch");
    }
    if(profile) {
        CHECK(cudaProfilerStart());
        launch(0);
#ifdef Q4_TILE_HEAD
        launch(7);launch(8);
#ifdef Q4_MORE_HEAD
        launch(1);launch(2);
#endif
#else
        launch(4);
#endif
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    for(int pass=0;pass<8;pass++) for(int i=0;i<=12;i++) {
        int arm=pass&1?12-i:i;
        CHECK(cudaEventRecord(a));
        for(int k=0;k<8;k++) launch(arm);
        CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,a,b));
        printf("%d,%d,%d,%zu,%.4f\n",T,arm,pass,got.size(),ms*125);
    }
    CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(b));
}
int main(int argc,char**) try {
    Weights model("C:/models/Qwen4-35B-A3B");
    const auto &t=model.a.tensors.at("output.weight");
    require(t.type==Q6K && t.bytes==rows*1680,"unexpected matrix");
    Arena a; a.alloc(850*MiB);
    auto w=a.get<Byte>(t.bytes),u=a.get<Byte>(t.bytes);
    auto x=a.get<float>(8*2048),y=a.get<float>(8*rows);
    auto p=a.get<float4>(8*512);
    std::mt19937 gen(301);
    vector<float> v(8*2048);
    for(auto &value:v) value=(int(gen()%71099)-35797)/17003.f;
    CHECK(cudaMemcpy(x,v.data(),v.size()*4,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(u,t.host,t.bytes,cudaMemcpyHostToDevice));
    packHead<<<rows,256>>>(u,w);
    CHECK(cudaMemcpy(u,w,t.bytes,cudaMemcpyDeviceToDevice));
    recodeSix<512><<<rows,256>>>(u);
    packInputs<<<dim3(4,8),128>>>(x,p,2048,2048);
    if(argc>1) {trial<8>(w,u,(C)p,y,true);return 0;}
#ifndef Q4_WIDE_SIX
    trial<1>(w,u,x,y,false);
    trial<2>(w,u,(C)p,y,false);trial<3>(w,u,(C)p,y,false);
#endif
    trial<4>(w,u,(C)p,y,false);trial<6>(w,u,(C)p,y,false);trial<8>(w,u,(C)p,y,false);
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
