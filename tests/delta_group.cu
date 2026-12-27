// Synthetic FP32 post-convolution inputs. Require the same output and
// persistent recurrent state as the production update at each boundary.
#include "../src/engine.cuh"
#include "../src/delta_group.cuh"
#include <cuda_profiler_api.h>
#include <random>

namespace {
constexpr int arms = 21, steps = 4, guard = 32, memory = 4096*128;
void launch(int arm, C x, C ba, F state, F out, int b) {
    using recurrent::deltaGroup;
    switch (arm) {
    case 0: return delta<<<1024,128>>>(x,ba,state,out,b);
#define TEST_GROUP(I,L,R,U,H) \
    case I: return deltaGroup<L,R,U><<<4096*L/(R*H),H>>>(x,ba,state,out,b)
        TEST_GROUP(1,32,1,1,128);
        TEST_GROUP(2,32,1,2,128);
        TEST_GROUP(3,32,1,4,128);
        TEST_GROUP(4,32,1,8,128);
        TEST_GROUP(5,32,2,1,128);
        TEST_GROUP(6,32,2,2,128);
        TEST_GROUP(7,32,2,4,128);
        TEST_GROUP(8,32,4,1,128);
        TEST_GROUP(9,32,4,2,128);
        TEST_GROUP(10,16,1,1,128);
        TEST_GROUP(11,16,1,2,128);
        TEST_GROUP(12,16,1,4,128);
        TEST_GROUP(13,16,2,1,128);
        TEST_GROUP(14,16,2,2,128);
        TEST_GROUP(15,16,2,4,128);
        TEST_GROUP(16,8,1,1,128);
        TEST_GROUP(17,8,1,2,128);
        TEST_GROUP(18,8,2,1,128);
        TEST_GROUP(19,16,1,2,64);
        TEST_GROUP(20,16,1,2,256);
#undef TEST_GROUP
    default: throw std::runtime_error("recurrent arm");
    }
}

void measure(int seed, int batch, int probe) {
    std::mt19937 rng(seed+batch);
    auto random = [&]() { return float(int(rng()%65537)-32768)/32768; };
    auto gate = [&]() { return (random()+1)*0.5f; };
    vector<float> x(batch*steps*12288), ba(batch*steps*64), init(memory+guard);
    for (int t=0; t<batch*steps; ++t) {
        for (int i=0; i<12288; ++i)
            x[t*12288+i] = random()*(i < 4096 ? 0.15f : 2.f);
        for (int i=0; i<32; ++i) {
            ba[t*64+i] = gate();
            ba[t*64+32+i] = t%11 ? 0.90f+0.1f*gate() : gate();
        }
    }
    for (int i=0; i<memory; ++i)
        init[i] = random();
    std::memset(init.data()+memory,255,guard*sizeof(float));
    Arena arena;
    arena.alloc(96*MiB);
    auto upload = [&](const vector<float> &src) {
        F dst = arena.get<float>(src.size());
        CHECK(cudaMemcpy(dst,src.data(),src.size()*4,cudaMemcpyHostToDevice));
        return dst;
    };
    F values=upload(x), params=upload(ba), start=upload(init);
    int output = batch*4096;
    F state = arena.get<float>(memory+guard), y = arena.get<float>(output+guard);
    auto reset = [&]() {
        CHECK(cudaMemcpyAsync(state,start,(memory+guard)*4,cudaMemcpyDeviceToDevice));
    };
    auto run = [&](int arm, int step) {
        launch(arm,values+step*batch*12288,params+step*batch*64,state,y,batch);
    };
    vector<float> got(memory+output+2*guard);
    vector<vector<float>> gold(steps);
    for (int a=0; a<arms; ++a) {
        if (probe && a && a!=probe)
            continue;
        reset();
        for (int j=0; j<steps; ++j) {
            CHECK(cudaMemset(y,255,(output+guard)*4));
            run(a,j);
            CHECK(cudaMemcpy(got.data(),state,(memory+guard)*4,cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(got.data()+memory+guard,y,(output+guard)*4,cudaMemcpyDeviceToHost));
            if (a==0) {
                for (int k=0; k<memory; ++k)
                    require(std::isfinite(got[k]),"invalid state");
                for (int k=0; k<output; ++k)
                    require(std::isfinite(got[memory+guard+k]),"invalid output");
                for (int k=0; k<guard; ++k)
                    require(std::isnan(got[memory+k]) && std::isnan(got[memory+guard+output+k]),"overrun");
                gold[j] = got;
            } else if (std::memcmp(got.data(),gold[j].data(),got.size()*4)) {
                fprintf(stderr,"arm=%d chunk=%d length=%d\n",a,j,batch);
                throw std::runtime_error("recurrent state or output mismatch");
            }
        }
    }
    if (probe) {
        reset();
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStart());
        run(0,0);
        reset();
        run(probe,0);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaProfilerStop());
        return;
    }
    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int pass=0; pass<8; ++pass) {
        for (int i=0; i<arms; ++i) {
            int a=(pass+seed)%2 ? arms-1-i : i;
            reset();
            CHECK(cudaEventRecord(begin));
            for (int j=0; j<steps; ++j)
                run(a,j);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            printf("%d,%d,%d,%d,%d,%d,%.5f\n",seed,batch,pass,a,memory*steps,output*steps,ms*1000/steps);
        }
        fflush(stdout);
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc,char **argv) try {
    require(argc==2 || argc==3,"usage: delta_group seed [profile_arm]");
    int seed=std::stoi(argv[1]), probe=argc==3 ? std::stoi(argv[2]) : 0;
    require(argc==2 || (probe>0 && probe<arms),"bad arm");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    puts("seed,batch,pass,arm,state_floats,output_floats,us");
    measure(seed,256,probe);
    if (!probe)
        measure(seed,240,probe);
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
