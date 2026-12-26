#include "../src/qsa.cuh"
#include "../src/page_filter.cuh"
#include "../src/grouped.cuh"
#include <numeric>
#include <random>
#include <cuda_profiler_api.h>

static_assert(sizeof(PageFilter)*8<=sizeof(Groups));
constexpr int strideMax=65536;
struct Test {
    Input *in;
    F scores;
    int *ids;
    PageFilter *rows;
    cudaStream_t stream;
    Test() {
        size_t free,total;
        CHECK(cudaMemGetInfo(&free,&total));
        require(free>20000ull*1024*1024,"busy GPU");
        CHECK(cudaMalloc(&in,8*sizeof(Input)));
        CHECK(cudaMalloc(&scores,8*strideMax*4));
        CHECK(cudaMalloc(&ids,8*512*4));
        CHECK(cudaMalloc(&rows,8*sizeof(PageFilter)));
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Test() {
        cudaStreamDestroy(stream);
        cudaFree(in); cudaFree(scores); cudaFree(ids); cudaFree(rows);
    }
    void run(int act,int stride,int b) {
        switch(act) {
        case 0:
            if (stride<=37888)
                registerSelect<37><<<b,1024,0,stream>>>(in,scores,stride,ids);
            else
                parallelSelect<<<b,512,0,stream>>>(in,scores,stride,ids);
            break;
#define TRY(A,S,T) case A: selectPages<S,T>(stream,in,scores,stride,ids,b,rows);break
        TRY(1,19,256);
        TRY(2,19,512);
        TRY(3,18,256);
        TRY(4,18,512);
        TRY(5,20,256);
        TRY(6,20,512);
#undef TRY
        }
    }
    void test(int end,int b,int mode,bool profile=false) {
        int stride=(end+3)/4;
        vector<Input> inputs(b);
        vector<float> x(b*stride,-1.f);
        vector<int> expected(512*b,-1),out(512*b);
        std::mt19937 rng(2026+b+end);
        for(int t=0;t<b;t++) {
            inputs[t].pos=end-b+t;
            int n=(inputs[t].pos+1)/4;
            float *s=x.data()+t*stride;
            for(int j=0;j<n;j++) {
                float z=0;
                if (!mode || mode==4) for(int k=0;k<4;k++) z+=std::max(0.f,std::normal_distribution<float>()(rng));
                s[j]=mode==0?z:mode==1?1.f:mode==2?float(rng()%150):
                     mode==3?float(j%13==0):mode==4?std::ldexp(z,10*(t%3-1)):
                     mode==5?float(j<1024+(t%3)-1):float((j/128)%3);
            }
            if(mode && n>512) s[n-1]=1e6f;
            if(n<=512) continue;
            vector<int> p(n);
            std::iota(p.begin(),p.end(),0);
            std::stable_sort(p.begin(),p.end(),[&](int a,int b){return s[a]>s[b];});
            std::sort(p.begin(),p.begin()+512);
            std::copy_n(p.begin(),512,expected.begin()+512*t);
        }
        CHECK(cudaMemcpyAsync(in,inputs.data(),b*sizeof(Input),cudaMemcpyHostToDevice,stream));
        CHECK(cudaMemcpyAsync(scores,x.data(),x.size()*4,cudaMemcpyHostToDevice,stream));
        constexpr int count=7;
        cudaGraphExec_t graphs[count]={};
        int fallbacks[count]={};
        for(int a=0;a<count;a++) {
            CHECK(cudaMemsetAsync(ids,255,b*512*4,stream));
            run(a,stride,b);
            CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaMemcpy(out.data(),ids,b*512*4,cudaMemcpyDeviceToHost));
            if(out!=expected){
                size_t j=std::mismatch(out.begin(),out.end(),expected.begin()).first-out.begin();
                fprintf(stderr,"end=%d b=%d mode=%d arm=%d at=%zu got=%d want=%d\n",end,b,mode,a,j,out[j],expected[j]);
                throw std::runtime_error("incorrect selected page");
            }
            if(mode) continue;
            if(a) for(int t=0;t<b;t++){
                int n;
                CHECK(cudaMemcpy(&n,&rows[t].count,4,cudaMemcpyDeviceToHost));
                fallbacks[a]+=n>1024;
            }
            cudaGraph_t graph;
            CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            for(int r=0;r<20;r++) run(a,stride,b);
            CHECK(cudaStreamEndCapture(stream,&graph));
            CHECK(cudaGraphInstantiate(&graphs[a],graph,0));
            CHECK(cudaGraphDestroy(graph));
            CHECK(cudaGraphLaunch(graphs[a],stream));
            CHECK(cudaStreamSynchronize(stream));
        }
        if(mode) return;
        if(profile) {
            CHECK(cudaProfilerStart());
            run(0,stride,b); run(1,stride,b);
            CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaProfilerStop());
        }
        cudaEvent_t start,stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        for(int pass=0;pass<8;pass++) for(int i=0;i<count;i++){
            int a=pass%2?count-1-i:i;
            CHECK(cudaEventRecord(start,stream));
            CHECK(cudaGraphLaunch(graphs[a],stream));
            CHECK(cudaEventRecord(stop,stream));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,start,stop));
            printf("%d,%d,%d,%d,%d,%.3f\n",end,b,a,pass,fallbacks[a],ms*50);
        }
        CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
        for(auto g:graphs) CHECK(cudaGraphExecDestroy(g));
        fflush(stdout);
    }
};
int main(int argc,char**) try {
    Test test;
    puts("end,batch,arm,pass,fallback,us");
    if(argc>1){test.test(150512,6,0,true);return 0;}
    for(int end:{2048,2053,4097,150512,151552,151556,192574,244270,262144})
        for(int m=1;m<=6;m++) test.test(end,8,m);
    for(int end:{150512,192574,262144})
        for(int b:{1,2,3,4,6,8}) test.test(end,b,0);
    fprintf(stderr,"exact pages for 432 adversarial and 72 timed rows for all 7 arms\n");
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
