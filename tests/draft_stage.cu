// Standalone bit checks for live and publication producers. Never load model weights.
#include "../src/dflash.cuh"
#include <cstring>
#include <cmath>

using proposal::bf;

template<class T>
struct Plane {
    T *p = nullptr;
    vector<T> host;
    explicit Plane(int n):host(n) { CHECK(cudaMalloc(&p,n*sizeof(T))); }
    ~Plane() { cudaFree(p); }
    Plane(const Plane&)=delete;
    Plane& operator=(const Plane&)=delete;
    void send() { CHECK(cudaMemcpy(p,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    void fetch() { CHECK(cudaMemcpy(host.data(),p,host.size()*sizeof(T),cudaMemcpyDeviceToHost)); }
};

size_t checks = 0;
template<class T>
void compare(const char *name, Plane<T>& ref, Plane<T>& result, size_t n) {
    ref.fetch();
    result.fetch();
    require(n<=ref.host.size() && ref.host.size()==result.host.size(),"check size");
    for (size_t i=0; i<ref.host.size(); ++i) {
        if (memcmp(&ref.host[i],&result.host[i],sizeof(T))) {
            fprintf(stderr,"%s difference at %zu of %zu\n",name,i,n);
            throw std::runtime_error("producer mismatch");
        }
        if (i<n)
            require(std::isfinite(float(ref.host[i])),"nonfinite");
    }
    checks+=n;
}

template<class T>
void poison(Plane<T>& ref, Plane<T>& result, int n) {
    CHECK(cudaMemset(ref.p,0xff,ref.host.size()*sizeof(T)));
    CHECK(cudaMemset(result.p,0xff,result.host.size()*sizeof(T)));
    CHECK(cudaMemset(result.p,0x21,n*sizeof(T)));
}

int main() try {
    constexpr int d=proposal::D, count=8*6144;
    Plane<float> x(count), u(count), a(count+32), b(count+32);
    Plane<bf> base(8192), r(count+32), s(count+32);
    Plane<int2> args(1);
    Plane<float> refState(count+32), state(count+32);
    constexpr int slots = (2048+8192+8)*256+32;
    Plane<float> oldK(slots), oldV(slots), newK(slots), newV(slots);
    std::mt19937 rng(227791);
    for (int trial=0;trial<4;trial++) {
        auto randomValue = [&]() { return float(int(rng()%131071)-65535)*(trial==0 ? 0.0f : 0.000137f); };
        for (auto &v:x.host) v=randomValue();
        for (auto &v:u.host) v=randomValue();
        for (auto &v:base.host) v=__float2bfloat16(randomValue());
        x.send(); u.send(); base.send();
        args.host[0]=make_int2(0,trial==3 ? 8191 : trial*1024);
        args.send();
        for(int rows=1;rows<=8;rows++) {
            int n=rows*d;
            poison(a,b,n);
            poison(r,s,n);
            proposal::rms<<<rows,256>>>(x.p,base.p,a.p,d);
            proposal::cast<<<n/256,256>>>(a.p,r.p);
            proposal::stagedRms<<<rows,256>>>(x.p,base.p,b.p,s.p);
            compare("normalized",a,b,n);
            compare("normalized bf16",r,s,n);
            poison(a,b,n);
            poison(r,s,n);
            proposal::stagedRms<<<rows,256>>>(x.p,base.p,a.p,r.p);
            proposal::joinedRms<false><<<rows,256>>>(x.p,nullptr,nullptr,nullptr,base.p,b.p,s.p);
            compare("joined plain",a,b,n);
            compare("joined plain bf16",r,s,n);
            poison(refState,state,n);
            CHECK(cudaMemcpy(state.p,u.p,n*sizeof(float),cudaMemcpyDeviceToDevice));
            CHECK(cudaMemcpy(refState.p,u.p,n*sizeof(float),cudaMemcpyDeviceToDevice));
            poison(a,b,n);
            poison(r,s,n);
            proposal::conv<<<rows*8,256>>>(x.p,u.p,base.p,refState.p,1);
            proposal::stagedRms<<<rows,256>>>(refState.p,base.p,a.p,r.p);
            proposal::joinedRms<true><<<rows,256>>>(state.p,x.p,u.p,base.p,base.p,b.p,s.p);
            compare("joined state",refState,state,n);
            compare("joined RMS",a,b,n);
            compare("joined RMS bf16",r,s,n);
            for(int heads:{2,16}) {
                if (heads==16 && rows!=8) continue;
                int blocks=rows*heads;
                int pos=trial==3 ? 251669 : trial*75000+2048;
                poison(a,b,blocks*128);
                CHECK(cudaMemcpy(a.p,x.p,blocks*128*sizeof(float),cudaMemcpyDeviceToDevice));
                CHECK(cudaMemcpy(b.p,x.p,blocks*128*sizeof(float),cudaMemcpyDeviceToDevice));
                proposal::rms<<<blocks,256>>>(a.p,base.p,a.p,128);
                proposal::rotate<<<blocks,64>>>(a.p,pos,heads,args.p);
                proposal::normRotate<<<blocks,256>>>(b.p,base.p,pos,heads,args.p);
                compare("staged rotary",a,b,blocks*128);
                CHECK(cudaMemcpy(b.p,x.p,blocks*128*sizeof(float),cudaMemcpyDeviceToDevice));
                proposal::joinedRotate<false><<<blocks,128>>>(b.p,base.p,pos,heads,args.p,nullptr,nullptr,nullptr);
                if (heads==2) {
                    const int start=(2048+args.host[0].y)*256;
                    const int width=rows*256;
                    // Blank every slot, then compare the complete arenas. Both
                    // the preceding prefix and unaccepted suffix must be intact.
                    poison(oldK,newK,0);
                    poison(oldV,newV,0);
                    proposal::publishAccepted<<<rows,256>>>(a.p,u.p,oldK.p,oldV.p,args.p);
                    CHECK(cudaMemcpy(state.p,x.p,width*sizeof(float),cudaMemcpyDeviceToDevice));
                    proposal::joinedRotate<true><<<blocks,128>>>(state.p,base.p,pos,heads,args.p,u.p,newK.p,newV.p);
                    for (auto pair : {std::make_pair(&oldK,&newK),std::make_pair(&oldV,&newV)}) {
                        pair.first->fetch();
                        pair.second->fetch();
                        require(!memcmp(pair.first->host.data(),pair.second->host.data(),slots*sizeof(float)),
                                "joined publication boundary");
                        for (int j=start;j<start+width;j++)
                            require(std::isfinite(pair.second->host[j]),"invalid publication");
                        checks+=width;
                    }
                }
                compare("rotary",a,b,blocks*128);
            }
        }
        poison(r,s,8*d);
        proposal::conv<<<64,256>>>(x.p,u.p,base.p,a.p,0);
        proposal::cast<<<64,256>>>(a.p,r.p);
        proposal::stagedConv<<<64,256>>>(x.p,u.p,base.p,s.p);
        compare("conv",r,s,8*d);
        poison(r,s,count);
        CHECK(cudaMemcpy(a.p,x.p,count*sizeof(float),cudaMemcpyDeviceToDevice));
        proposal::gate<<<192,256>>>(a.p,u.p);
        proposal::cast<<<192,256>>>(a.p,r.p);
        proposal::stagedGate<<<192,256>>>(x.p,u.p,s.p);
        compare("gate",r,s,count);
        CHECK(cudaGetLastError());
    }
    printf("Matched %zu producer outputs including signed zero and full offsets\n",checks);
    return 0;
} catch(const std::exception& e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
