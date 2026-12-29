// Measure the signed second-byte conversion with a folded reduction.
// Use the v90 live input captures and include packing on every invocation.
#include "replay_products.cuh"
#include "balanced_order.cuh"

namespace signed_fold {
#ifdef QRAFT_PARITY_FOLD
constexpr bool parity = true;
#else
constexpr bool parity = false;
#endif

struct Sample {
    replay::Product *p;
    F input;
    float4 *panel;
    vector<float> plain;

    void load(Arena &a, replay::Product &sample) {
        p = &sample;
        p->load(a);
        int size = 256*p->n;
        input = a.get<float>(size);
        panel = a.get<float4>(size/4+16);
        vector<float> packed(size);
        plain.resize(size);
        CHECK(cudaMemcpy(packed.data(),p->x,size*4,cudaMemcpyDeviceToHost));
        for (int t=0; t<256; ++t) for (int k=0; k<p->n; ++k)
            plain[t*p->n+k] = packed[4*((t/4)*p->n+k)+t%4];
        CHECK(cudaMemcpy(input,plain.data(),size*4,cudaMemcpyHostToDevice));
    }

    template<int N, int Arm>
    void apply(int b) const {
        dim3 grid(4,b/16,p->m/64), packGrid(N/256,b/4);
        if constexpr (Arm<2)
            zipPositions<4,N><<<packGrid,256>>>(input,panel);
        else
            prompt_fold::pack<N,N,parity ? 4 : Arm><<<packGrid,256>>>(input,panel);
        if constexpr (Arm==0)
            zippedPrompt<N,4,4,16,4,3,false><<<grid,128>>>(p->w,panel,p->y,p->m);
        else if constexpr (Arm==1)
            byte_q8::product<N,5><<<grid,128>>>(p->w,panel,p->y,p->m);
        else if constexpr (parity && Arm==2)
            prompt_fold::projection<N,16,4,3,false,4><<<grid,128>>>(p->w,panel,p->y,p->m);
        else
            signedFold<N,parity ? 4 : Arm><<<grid,128>>>(p->w,panel,p->y,p->m);
    }

    template<int N>
    void dispatch(int arm, int b) const {
        switch (arm) {
            case 0: apply<N,0>(b); break;
            case 1: apply<N,1>(b); break;
            case 2: apply<N,2>(b); break;
            case 3: apply<N,3>(b); break;
        }
    }

    void run(int arm, int b=256) const {
        if (p->n==2048) dispatch<2048>(arm,b);
        else dispatch<4096>(arm,b);
    }

    void verify(int arm, int b) const {
        int n = p->n, m = p->m;
        CHECK(cudaMemset(panel,255,(256*n+64)*4));
        CHECK(cudaMemset(p->y,255,(256*m+64)*4));
        run(arm,b);
        CHECK(cudaGetLastError());
        vector<unsigned> data(256*m+64);
        CHECK(cudaMemcpy(data.data(),p->y,data.size()*4,cudaMemcpyDeviceToHost));
        require(!memcmp(data.data(),p->ref.data(),b*m*4),"folded result mismatch");
        for (int i=b*m; i<256*m+64; ++i) require(data[i]==~0u,"result fence");
        data.resize(256*n+64);
        CHECK(cudaMemcpy(data.data(),panel,data.size()*4,cudaMemcpyDeviceToHost));
        for (int t=0; t<b; ++t) for (int k=0; k<n; ++k) {
            int flip = arm<2 ? 0 : parity ? (k/2)%16 : (k & (arm==2 ? 24 : 28))/4;
            require(!memcmp(&data[4*((t/4)*n+k)+t%4],&plain[(t^flip)*n+k],4),"panel mismatch");
        }
        for (int i=b*n; i<256*n+64; ++i) require(data[i]==~0u,"panel fence");
    }
};
}

int main(int argc,char **argv) try {
    require(argc==2,"usage: signed_fold check|profile|seed");
    string opt = argv[1];
    bool profile = opt=="profile", test = opt=="check";
    int seed = profile || test ? 0 : std::stoi(opt);
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"busy GPU");
    Arena arena;
    arena.alloc(512*MiB);
    signed_fold::Sample cases[9];
    for (int i=0; i<9; ++i) {
        cases[i].load(arena,replay::cases[i]);
        for (int arm=0; arm<4; ++arm)
            for (int b : {240,256}) cases[i].verify(arm,b);
    }
    if (profile || test) {
        if (profile) {
            CHECK(cudaProfilerStart());
            for (auto &c:cases) for (int arm=0;arm<4;arm++) c.run(arm);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
        }
        puts("token,layer,inputs,outputs,exact_per_arm");
        for (auto &c:cases) c.p->check();
        return 0;
    }
    balanced_order::Clocks clocks;
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    puts("seed,token,layer,inputs,outputs,exact,pass,slot,arm,us,before_mhz,after_mhz");
    // Spread observations over the full capture rather than measuring
    // all repeats of one shape at the initial clock.
    constexpr int reps = 12;
    for (int p=-1;p<24;p++) {
        for (int i=0;i<9;i++) {
            auto &c = cases[seed%2 ? 8-i : i];
            for (int j=0;j<4;j++) {
                int arm = balanced_order::choose(p,j,seed);
                unsigned before = clocks.sm();
                CHECK(cudaEventRecord(begin));
                for (int rep=0;rep<reps;rep++) c.run(arm);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                unsigned after = clocks.sm();
                float ms;
                CHECK(cudaEventElapsedTime(&ms,begin,end));
                if (p>=0) printf("%d,%d,%d,%d,%d,%zu,%d,%d,%d,%.6f,%u,%u\n",
                                 seed,c.p->token,c.p->layer,c.p->n,c.p->m,c.p->ref.size(),
                                 p,j,arm,ms*1000/reps,before,after);
            }
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
