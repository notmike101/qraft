// Replay the exact packed panels and weights collected by capture_q8.
// The files contain private prompt state. Never publish their contents.
#include "replay_products.cuh"

int main() try {
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Arena arena;
    arena.alloc(512*MiB);
    auto &cases = replay::cases;
    for (auto &c : cases) c.load(arena);
    for (int rep=0;rep<4;++rep)
        for (auto &c : cases) c.launch();
    for (auto &c : cases) CHECK(cudaMemset(c.y,255,(c.ref.size()+64)*sizeof(float)));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaProfilerStart());
    for (auto &c : cases) c.launch();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaProfilerStop());
    puts("token,layer,inputs,outputs,exact");
    for (auto &c : cases) c.check();
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
