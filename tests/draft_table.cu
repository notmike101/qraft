// Isolate proposal coverage from target verification. The original table is
// saved before any reply is generated. Extend it in vocabulary order only.
#include "../src/dflash.cuh"
#include "proposal_file.h"
#include <filesystem>

namespace {
using namespace proposal;
__global__ void gatherHead(const uint4 *src, const int *ids, uint4 *dst) {
    int row = blockIdx.x;
    dst[row*256+threadIdx.x] = src[ids[row]*256+threadIdx.x];
}

vector<int> extended(const vector<int> &base,int n);

struct Replay {
    Arena mem;
    bf *all, *rows, *input;
    uint4 *packed;
    int *ids;
    float *logits;
    MaxPair *list, *reduced;

    Replay(const Tensor &lm) {
        static_assert(sizeof(audit::Pick) == sizeof(MaxPair));
        require(lm.type==Q6K && lm.bytes==N*8*210, "head matrix");
        mem.alloc(3456*MiB);
        all = mem.get<bf>(N*D);
        rows = mem.get<bf>(N*D);
        packed = mem.get<uint4>(N*D/8);
        ids = mem.get<int>(N);
        logits = mem.get<float>(N*7);
        input = mem.get<bf>(7*D);
        list = mem.get<MaxPair>(7*970*16);
        reduced = mem.get<MaxPair>(7*16);
        CHECK(cudaMemcpy(rows,lm.host,lm.bytes,cudaMemcpyHostToDevice));
        head<<<N*8,256>>>(reinterpret_cast<B>(rows),all);
        CHECK(cudaDeviceSynchronize());
    }

    void pack(const vector<int> &table) {
        const int n = int(table.size());
        require(n>0 && n<=N && n%256==0,"draft row count");
        CHECK(cudaMemcpy(ids,table.data(),n*4,cudaMemcpyHostToDevice));
        gatherHead<<<n,256>>>(reinterpret_cast<const uint4 *>(all),ids,reinterpret_cast<uint4 *>(rows));
        packDraftTiles<<<n,256>>>(rows,packed,D);
        CHECK(cudaDeviceSynchronize());
    }

    void run(int n) {
        draftTile<2,4,7><<<n/16,64>>>(packed,input,logits,n,D);
        shortlist<<<dim3(n/256,7),256>>>(logits,list,ids);
        mergeRuns<<<7,1024>>>(list,reduced,n/256);
    }

    void trial(audit::Recording &f, const string &root, int n, bool profile) {
        auto table = extended(f.table,n);
        pack(table);
        std::ofstream out;
        if (!profile && table!=f.table) {
            string path=root+"/extend"+std::to_string(n)+".bin";
            require(!std::filesystem::exists(path),"extension already exists");
            out.open(path, std::ios::binary);
            int header[] = {0x51434831,1,f.runs,f.reserve,n};
            out.write(reinterpret_cast<char *>(header),sizeof(header));
            out.write(reinterpret_cast<char *>(table.data()),n*sizeof(int));
        }
        for (const auto &row : f.frames) {
            CHECK(cudaMemcpy(input,row.activation,sizeof(row.activation),cudaMemcpyHostToDevice));
            run(n);
            audit::Frame result = row;
            CHECK(cudaMemcpy(result.top,reduced,sizeof(row.top),cudaMemcpyDeviceToHost));
            if (table==f.table)
                require(!std::memcmp(row.top,result.top,sizeof(row.top)),"original logits or IDs differed");
            if (profile) {
                CHECK(cudaProfilerStart());
                run(n);
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaProfilerStop());
                return;
            }
            if (out.is_open())
                out.write(reinterpret_cast<const char *>(&result),sizeof(result));
        }
        if (out.is_open()) {
            out.flush();
            require(out.good(),"writing expanded table");
        }
        fprintf(stderr,"rows=%d frames=%zu original=%d\n",n,f.frames.size(),int(table==f.table));
    }
};

vector<int> extended(const vector<int> &base,int n) {
    auto table=base;
    for (int id=0; int(table.size())<n && id<N; ++id)
        if (!std::binary_search(base.begin(),base.end(),id))
            table.push_back(id);
    std::sort(table.begin(),table.end());
    require(int(table.size())==n,"table size");
    return table;
}
} // namespace

int main(int argc, char **argv) try {
    require(argc==2 || argc==3,"usage: draft_table audit-directory [rows-to-profile]");
    string root = argv[1];
    size_t available,total;
    CHECK(cudaMemGetInfo(&available,&total));
    require(available>=23000*MiB,"GPU busy");
    audit::Recording frames(root+"/proposals.bin");
    require(frames.table.size()==26624,"expected 26K table");
    Weights model("C:/models/Qwen4-35B-A3B");
    Replay test(model.a.tensors.at("output.weight"));
    if (argc==3) {
        test.trial(frames,root,std::stoi(argv[2]),true);
        return 0;
    }
    int shapes[]={26624,28672,32768,40960,53248,248320};
    for (int n : shapes)
        test.trial(frames,root,n,false);
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    puts("pass,rows,us");
    for (int pass=0; pass<10; ++pass)
        for (int j=0; j<6; ++j) {
            int n=shapes[pass%2?5-j:j];
            test.pack(extended(frames.table,n));
            CHECK(cudaMemcpy(test.input,frames.frames.at(pass).activation,7*D*2,cudaMemcpyHostToDevice));
            for (int i=0;i<4;++i)
                test.run(n);
            CHECK(cudaEventRecord(begin));
            for (int i=0;i<64;++i)
                test.run(n);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,begin,end));
            printf("%d,%d,%.5f\n",pass,n,1000*ms/64);
        }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
    return 0;
} catch (const std::exception &err) {
    fprintf(stderr,"%s\n",err.what());
    return 1;
}
