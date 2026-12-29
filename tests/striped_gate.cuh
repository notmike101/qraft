// Keep sampled data in RAM only. Nsight Compute can otherwise back up the
// entire loaded model during kernel replay, exhausting the diagnostic margin.
#include "gate_sample.cuh"

static void stripeMargin() {
    size_t available, total;
    CHECK(cudaMemGetInfo(&available, &total));
    require(available >= 640 * MiB, "striped gate headroom");
    printf("stripe_free=%zu\n", available);
}

struct StripeSample {
    int width, slots, size;
    vector<Byte> planes, gate, up;
    std::unique_ptr<GateRows> rows;

    void capture(int l, int b) {
        auto &h = layers[l];
        width = b;
        slots = h.bank.slots;
        size = h.bank.gate;
        auto copy = [](vector<Byte> &dst, B src, size_t bytes) {
            dst.resize(bytes);
            CHECK(cudaMemcpy(dst.data(), src, bytes, cudaMemcpyDeviceToHost));
        };
        rows = std::make_unique<GateRows>();
        CHECK(cudaMemcpy(rows.get(), recorded+l, sizeof(GateRows), cudaMemcpyDeviceToHost));
        copy(planes, h.bank.base, h.bank.offset(2, slots));
        copy(gate, h.gate, gate_sample::sharedBytes);
        copy(up, h.up, gate_sample::sharedBytes);
    }

    void replay(cudaStream_t s) const {
        Arena storage;
        storage.alloc(planes.size()+gate.size()+up.size()+sizeof(GateRows)+1024);
        auto load = [&](const vector<Byte> &data) {
            auto p = storage.get<Byte>(data.size());
            CHECK(cudaMemcpy(p, data.data(), data.size(), cudaMemcpyHostToDevice));
            return p;
        };
        layers[0] = {{nullptr,load(planes),size,0,slots},load(gate),load(up)};
        recorded = storage.get<GateRows>(1);
        CHECK(cudaMemcpy(recorded, rows.get(), sizeof(GateRows), cudaMemcpyHostToDevice));
        auto output = std::make_unique<GateRows>();
        for (int arm=0; arm<4; arm++) {
            stripeMargin();
            CHECK(cudaMemsetAsync(recorded->result, 255, sizeof(recorded->result), s));
            if (size==589824) launchGate<typeA>(0,width,arm,s);
            else launchGate<typeB>(0,width,arm,s);
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(output.get(),recorded,sizeof(GateRows),cudaMemcpyDeviceToHost));
            for (int t=0; t<width; t++)
                require(!memcmp(output->result+t*9216,rows->expected+t*9216,4608*4),"profile mismatch");
        }
        stripeMargin();
    }
};

static StripeSample stripes[4];

static void saveStripe(int type, int b) {
    for (int l=0; l<40; l++)
        if (firstFormat(layers[l].bank)==(type==typeA)) {
            stripes[(b==8 ? 2 : 0)+(type==typeB)].capture(l,b);
            return;
        }
    require(false,"missing stripe format");
}

static void profileStripes() {
    if (!stripes[0].rows) return;
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    CHECK(cudaProfilerStart());
    for (const auto &p : stripes) p.replay(s);
    CHECK(cudaProfilerStop());
    CHECK(cudaStreamDestroy(s));
}
