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
