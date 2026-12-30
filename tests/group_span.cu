// Equal 3,072-position strips (6,144 for the eight-chunk probe). All arms build lists, stage both tile types,
// compute activated gate/up and write every down result at its source rank.
#include "../src/engine.cuh"
#ifdef FOLDED_GATE
#include "../src/folded_gate.cuh"
#endif
#ifdef PAIRED_STAGE
#include "balanced_order.cuh"
#endif
#if defined(SIX_PAIR) || defined(PAIRED_STAGE)
#include "../src/six_pair.cuh"
#endif
#ifdef DOWN_ADDRESS
#include "down_address.cuh"
#endif
#ifdef LINKED_GATE
#include "linked_gate.cuh"
#ifdef EXPANDED_GATE
#include "expanded_gate.cuh"
#endif
#endif
#ifdef SHARED_CPU
#include "shared_expert.cuh"
#endif
#ifdef SHARED_STRIP
#include "shared_strip.cuh"
#endif
#include <random>
#include <cuda_profiler_api.h>
#ifdef COMPACT_DOWN
#include "compact_down.cuh"
#endif
#ifdef QUAD_ROUTES
#include "quad_routes.cuh"
#ifdef STEP_GATE
#include "step_gate.cuh"
#endif
#ifdef LIVE_GATE
#include "live_gate.cuh"
#endif
#ifdef STAGE_QUADS
#include "stage_quads.cuh"
#ifdef STRIDE_GRID
#include "stride_grid.cuh"
#endif
#endif
#endif

#ifdef EIGHT_WINDOW
#ifdef QUAD_DOWN
#include "quad_down.cuh"
#ifdef PREPARED_SIX
#include "prepared_six.cuh"
#ifdef HOT_SIX
#include "hot_six.cuh"
#endif
#endif
#endif
#include <type_traits>
#endif

namespace {
constexpr int length = 192574;
#ifdef EIGHT_WINDOW
#ifdef TEN_WINDOW
constexpr int positions = 10240;
#else
constexpr int positions = 6144;
#endif
// The small context has the smaller score buffer. Reserve a separate
// region for the dead scratch.normalized through scratch.coeff slots.
constexpr int panelBytes = 256*(16*33*258+150512/4)*sizeof(float);
#ifdef TEN_WINDOW
// Use through up and the low part of act. Reserve the top 2600
// columns of act for the mixer, with the token records in sweep space.
constexpr int actBytes = 256*(39116+8192-2600)*sizeof(float);
#else
constexpr int actBytes = 256*39116*sizeof(float);
#endif
constexpr int bank = panelBytes+256+actBytes;
#else
constexpr int positions = 3072;
constexpr int bank = 256*16*33*258*sizeof(float);
#endif
constexpr int rankSize = 8*2048;
constexpr int fence = 64;
struct Layer {
    B gate, up, down;
    C inputs;
    const int *ids;
    Byte *scratch;
#ifdef SHARED_STRIP
    shared_strip::Probe *shared = nullptr;
#endif
#ifdef SHARED_CPU
    shared_cpu::Probe *shared = nullptr;
#endif
};

void checkGuard(C ptr) {
    unsigned words[fence];
    CHECK(cudaMemcpy(words,ptr,sizeof(words),cudaMemcpyDeviceToHost));
    for (auto n : words) require(n==~0u,"loan fence");
}

template<int Batch, int T, int D>
void strip(const Layer &a, float *record = nullptr, int boundary = 0, [[maybe_unused]] int layout = 0, [[maybe_unused]] int window = -1) {
    using List = RouteGroups<Batch>;
    using Schedule = fusion_window::PanelSchedule<List>;
    static_assert((Batch==1024 || Batch==1536 || Batch==2048 || Batch==2560) && positions%Batch==0);
    constexpr bool delayed = Batch>=1536;
    constexpr int inputSize = delayed ? List::longRows*2048*4 : Batch*20480;
    constexpr int activation = (List::longRows+256)*512*4;
    static_assert(inputSize>=Batch*rankSize+fence);
    static_assert(inputSize>=(List::longRows+(delayed ? 0 : 256))*2048*4);
    static_assert(!delayed || (LongDownRows+256)*2048*4<=inputSize);
    Arena loan;
    loan.borrowed = true;
    loan.data = a.scratch;
    loan.size = bank;
#ifdef EIGHT_WINDOW
    constexpr bool big = Batch>=2048;
    loan.size = big ? panelBytes : 256*16*33*258*sizeof(float);
    F base = loan.get<float>(inputSize);
    static_assert(activation*sizeof(float)<=actBytes);
    F act = big ? reinterpret_cast<F>(a.scratch+panelBytes+256) : loan.get<float>(activation);
    if (record && big) CHECK(cudaMemset(a.scratch+panelBytes,255,256));
#else
    F base = loan.get<float>(inputSize), act = loan.get<float>(activation);
#endif
    auto list = loan.get<List>(1);
#ifdef QUAD_ROUTES
#ifdef EIGHT_WINDOW
#ifdef TEN_WINDOW
    using Wide = std::conditional_t<Batch==2560,ten_window::Schedule,eight_window::Schedule>;
#else
    using Wide = std::conditional_t<big,eight_window::Schedule,quad_routes::Schedule>;
#endif
    auto wide = loan.get<Wide>(1);
#elif defined(TRIPLE_GATE)
    auto combined = loan.get<triple_gate::Schedule>(1);
    auto wide = &combined->down;
#else
    auto wide = loan.get<quad_routes::Schedule>(1);
#endif
    auto index = &wide->base;
#else
    auto index = loan.get<Schedule>(1);
#endif
    // Account for the engine's router output, coefficients, choices and
    // shared gate scalar. Timing uses frozen choices outside the loan.
    // Ten chunks reuse the panel after routing. No live logits are
    // required by this strip, which starts with the recorded choices.
    if constexpr (Batch!=2560)
        loan.get<float>(Batch*256);
    [[maybe_unused]] auto coeff=loan.get<float>(Batch*8);
    loan.get<int>(Batch*8);
    [[maybe_unused]] auto scalar=loan.get<float>(Batch);
#ifdef SHARED_STRIP
    static_assert(Batch==2048 && inputSize>=Batch*(rankSize+512) && activation>=Batch*4096);
    if (record) {
        vector<float> values(Batch*8);
        for (int i=0;i<Batch*8;++i) values[i]=(1+((i+i/8)%8))/36.f;
        CHECK(cudaMemcpy(coeff,values.data(),values.size()*4,cudaMemcpyHostToDevice));
    }
#endif
#ifdef EIGHT_WINDOW
    if constexpr (Batch==2560)
        require(loan.used==176900608,"ten-chunk panel sizing");
    else if constexpr (big)
        require(loan.used==144877056,"eight-chunk panel sizing");
    else
#endif
    if constexpr (delayed)
        require(loan.size-loan.used==425472,"capacity mismatch");
#ifdef QUAD_ROUTES
#if defined(FORMAT_DOWN) || defined(STAGE_QUADS)
    constexpr bool wideSchedule = true;
#else
    const bool wideSchedule = layout!=0;
#endif
#endif
#ifdef LINKED_GATE
#ifdef EXPANDED_GATE
    auto runs = loan.get<expanded_gate::Runs>(1);
    auto endGuard = loan.get<float>(fence);
    if (record) CHECK(cudaMemset(endGuard,255,fence*4));
#else
    auto runs = loan.get<linked_gate::Runs>(1);
#endif
    static_assert(Batch==2048);
    require(loan.used<=loan.size,"run list exceeds panel");
#endif
#ifdef DOWN_ADDRESS
    static_assert(Batch==2048);
    auto records = loan.get<int4>(down_address::limit);
    auto recordFence = loan.get<float>(fence);
    if (record) CHECK(cudaMemset(recordFence,255,fence*4));
#endif
#ifdef HOT_SIX
    int limit = layout==2 ? 4 : 15;
    auto pick = loan.get<prepared_six::Selection>(1);
    auto products = loan.get<uint4>(limit*131072);
    require(loan.used+256<=loan.size,"Q6 workspace");
    auto guard = reinterpret_cast<F>(loan.data+loan.used);
    if (record) CHECK(cudaMemset(guard,255,256));
#endif
    for (int p=0;p<positions;p+=Batch) {
#ifdef SHARED_GRAPH
        if (window>=0 && p/Batch!=window) continue;
#endif
        C input = a.inputs + p*2048;
#ifdef SHARED_CPU
        a.shared->begin(layout,input);
#endif
        CHECK(cudaMemsetAsync(list->count,0,sizeof(list->count)));
        distribute<<<Batch*8/256,256>>>(list,a.ids+p*8,Batch*8);
        scheduleTails<<<1,256>>>(list);
#ifdef TEN_WINDOW
        if constexpr (Batch==2560)
            ten_window::group<<<1,32>>>(list,wide);
        else
            eight_window::group<<<1,32>>>(list,wide);
#else
#ifdef QUAD_ROUTES
#ifdef TRIPLE_GATE
        if (layout)
            triple_gate::group<<<1,32>>>(list,combined);
        else
#endif
#ifdef EIGHT_WINDOW
#if defined(LINKED_GATE) && !defined(EXPANDED_GATE)
        if (layout) linked_gate::schedule<<<1,32>>>(list,wide,runs);
        else
#endif
        if constexpr (big)
            eight_window::group<<<1,32>>>(list,wide);
        else
#endif
        if (wideSchedule)
            quad_routes::group<<<1,32>>>(list,wide);
        else
#endif
            fusion_window::compact<<<1,32>>>(list,index);
#endif
#ifdef PAIRED_STAGE
        // 0 control, 1 paired down only, 2 paired down with folded gate.
        if (layout!=2 || record)
#elif defined(FOLDED_GATE)
        // Only stage the reference input for the control or the extra untimed comparison.
        if (!layout || record)
#endif
            stageGateWindow(nullptr,list,input,base,!delayed);
#ifdef TEN_WINDOW
        if constexpr (Batch==2560)
            ten_window::gate<T>(nullptr,list,wide,a.gate,a.up,input,base,act);
        else
            eight_window::gate<T>(nullptr,list,wide,a.gate,a.up,input,base,act);
#elif defined(LINKED_GATE) || defined(FOLDED_GATE)
#ifdef PAIRED_STAGE
        if (layout==2) {
#else
        if (layout) {
#endif
            // Atomic route insertion can change the order. Use one list for
            // both gates, then check the independent final scatter by rank.
            vector<float> expected;
            if (record) {
                expected.resize(activation);
                CHECK(cudaMemset(act,255,activation*sizeof(float)));
                eight_window::gate<T>(nullptr,list,wide,a.gate,a.up,input,base,act);
                CHECK(cudaMemcpy(expected.data(),act,activation*sizeof(float),cudaMemcpyDeviceToHost));
                CHECK(cudaMemset(act,255,activation*sizeof(float)));
#ifndef FOLDED_GATE
                stageGateWindow(nullptr,list,input,base,false);
#endif
            }
#ifdef PAIRED_STAGE
            folded_gate::apply<T,2>(list,wide,a.gate,a.up,input,base,act);
#elif defined(FOLDED_GATE)
            if (layout==1)
                folded_gate::apply<T,1>(list,wide,a.gate,a.up,input,base,act);
            else
                folded_gate::apply<T,2>(list,wide,a.gate,a.up,input,base,act);
#else
#ifdef EXPANDED_GATE
            expanded_gate::mainGrid<T>(layout,list,wide,runs,a.gate,a.up,base,act);
#else
            linked_gate::mainGrid<T>(layout,list,runs,a.gate,a.up,base,act);
#endif
            linked_gate::remainder<T>(list,wide,a.gate,a.up,input,base,act);
#endif
            if (record) {
                vector<float> observed(activation);
                CHECK(cudaMemcpy(observed.data(),act,activation*sizeof(float),cudaMemcpyDeviceToHost));
                require(!memcmp(observed.data(),expected.data(),activation*sizeof(float)),"gate mismatch");
#ifdef EXPANDED_GATE
                expanded_gate::verify(list,wide,runs);
                checkGuard(endGuard);
#elif defined(LINKED_GATE)
                linked_gate::Runs host;
                int q;
                CHECK(cudaMemcpy(&host,runs,sizeof(host),cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(&q,&wide->quads,sizeof(q),cudaMemcpyDeviceToHost));
                require(host.joined<=linked_gate::capacity && host.left<=256 && host.joined>=0 &&
                            host.left>=0 && host.joined*2+host.left==q,"linked schedule");
#endif
            }
        } else {
            eight_window::gate<T>(nullptr,list,wide,a.gate,a.up,input,base,act);
        }
#elif defined(EIGHT_WINDOW)
        if constexpr (big)
            eight_window::gate<T>(nullptr,list,wide,a.gate,a.up,input,base,act);
        else
            quad_routes::apply<T>(nullptr,list,wide,a.gate,a.up,input,base,act);
#elif defined(TRIPLE_GATE)
        if (layout)
            triple_gate::apply<T,TRIPLE_GATE>(nullptr,list,combined,a.gate,a.up,input,base,act);
        else
            quad_routes::apply<T>(nullptr,list,wide,a.gate,a.up,input,base,act);
#elif defined(STEP_GATE)
        step_gate::apply<T>(layout,list,wide,a.gate,a.up,input,base,act);
#elif defined(LIVE_GATE)
        live_gate::apply<T>(layout,list,wide,a.gate,a.up,input,base,act);
#elif defined(STRIDE_GRID)
        stride_grid::gate<T>(layout,list,wide,a.gate,a.up,input,base,act);
#elif defined(STAGE_QUADS)
        stage_quads::apply<T>(layout,list,wide,a.gate,a.up,input,base,act);
#elif defined(FOLD_STORE)
        if (layout)
            quad_routes::apply<T,4,true>(nullptr,list,wide,a.gate,a.up,input,base,act);
        else
            quad_routes::apply<T>(nullptr,list,wide,a.gate,a.up,input,base,act);
#elif defined(FORMAT_DOWN)
        quad_routes::apply<T>(nullptr,list,wide,a.gate,a.up,input,base,act);
#elif defined(QUAD_ROUTES)
        quad_routes::gate<T>(layout,list,wide,a.gate,a.up,input,base,act);
#else
        if constexpr (delayed) {
            fusion_window::delayed<T>(nullptr,list,index,a.gate,a.up,input,base,act);
        } else
            fusion_window::project<T,true,true>(nullptr,list,index,a.gate,a.up,input,base,act);
#endif
        if (record) {
            CHECK(cudaMemset(base,255,(Batch*rankSize+fence)*sizeof(float)));
            Schedule h;
            CHECK(cudaMemcpy(&h,index,sizeof(h),cudaMemcpyDeviceToHost));
            int tails;
            CHECK(cudaMemcpy(&tails,&list->shortCount,sizeof(int),cudaMemcpyDeviceToHost));
            require(h.pairs>=0 && h.pairs<=Schedule::maxPair &&
                        h.singles>=0 && h.singles<=Schedule::maxSingle && tails>=0 && tails<=256,
                    "schedule capacity");
            if (delayed && boundary==-3) require(tails==256,"expected maximal tail list");
            if (delayed && boundary==-4) require(h.singles==Schedule::maxSingle,"expected maximal singles");
            if (delayed && boundary==-5) require(h.pairs==Schedule::maxPair,"expected maximal pairs");
#ifdef QUAD_ROUTES
            if (wideSchedule) {
                int q;
                CHECK(cudaMemcpy(&q,&wide->quads,sizeof(q),cudaMemcpyDeviceToHost));
                require(q>=0 && 2*q<=h.pairs && h.pairs-2*q<=256,"wide schedule capacity");
#ifdef TRIPLE_GATE
                if (layout) {
                    int n;
                    CHECK(cudaMemcpy(&n,&combined->triples,sizeof(n),cudaMemcpyDeviceToHost));
                    require(n>=0 && n<=h.singles && n<=h.pairs-2*q,"triple capacity");
                    for (int j=0;j<n;++j)
                        require(h.pair[h.pairs-n+j]+2==h.single[h.singles-n+j],"triple order");
                    if (boundary==-7) require(n==256,"expected maximal triples");
                }
#endif
                if (boundary==-6) require(q==Schedule::maxPair/2,"expected maximal quads");
            }
#endif
        }
#ifdef TEN_WINDOW
        if constexpr (Batch==2560)
            ten_window::down<D>(nullptr,list,index,a.down,act,base);
        else
            eight_window::down<D>(nullptr,list,index,a.down,act,base);
#elif defined(EIGHT_WINDOW)
#ifdef PAIRED_STAGE
        static_assert(big);
        if (layout && D==Q6K)
            six_pair::apply<2>(list,index,a.down,act,base);
        else
#elif defined(SIX_PAIR)
        static_assert(big && D==Q6K);
        if (layout==1)
            six_pair::apply<1>(list,index,a.down,act,base);
        else if (layout==2)
            six_pair::apply<2>(list,index,a.down,act,base);
        else
#endif
#ifdef DOWN_ADDRESS
        if (layout==1)
            down_address::apply<D>(list,index,reinterpret_cast<unsigned *>(records),a.down,act,base);
        else if (layout==2)
            down_address::apply<D>(list,index,records,a.down,act,base);
        else
#endif
#ifdef QUAD_DOWN
        static_assert(big && D==Q6K);
        if (layout)
#ifdef HOT_SIX
            prepared_six::cached(limit,list,index,a.down,act,base,pick,products,record!=nullptr);
#elif defined(PREPARED_SIX)
            prepared_six::apply(layout,list,wide,a.down,act,base);
#else
            quad_down::apply(layout,list,wide,a.down,act,base);
#endif
        else
#endif
        if constexpr (big)
            eight_window::down<D>(nullptr,list,index,a.down,act,base);
        else
            compact_down::apply<D>(nullptr,list,index,a.down,act,base);
#elif defined(SHARED_CPU)
        a.shared->release(layout,base,record!=nullptr);
        compact_down::apply<D>(nullptr,list,index,a.down,act,base);
#elif defined(STRIDE_GRID)
        stride_grid::down<D>(layout,list,index,a.down,act,base);
#elif defined(STAGE_QUADS) || defined(TRIPLE_GATE) || defined(LIVE_GATE)
        compact_down::apply<D>(nullptr,list,index,a.down,act,base);
#elif defined(FOLD_STORE)
        if (layout)
            compact_down::apply<D,4,3,true>(nullptr,list,index,a.down,act,base);
        else
            compact_down::apply<D>(nullptr,list,index,a.down,act,base);
#elif defined(FOLD_ROUTES)
        if (layout)
            compact_down::folded<D>(list,index,a.down,act,base);
        else
            compact_down::apply<D>(nullptr,list,index,a.down,act,base);
#elif defined(FORMAT_DOWN)
        // Arm zero is v85 in every layer. The two alternatives are
        // disjoint by weight type, so one run measures each independently.
        if (!layout)
            compact_down::apply<D>(nullptr,list,index,a.down,act,base);
        else if constexpr (D==Q5K)
            quad_routes::down<D>(4,list,wide,a.down,act,base);
        else
            compact_down::apply<D,4,4>(nullptr,list,index,a.down,act,base);
#elif defined(QUAD_ROUTES)
        quad_routes::down<D>(layout,list,wide,a.down,act,base);
#elif defined(COMPACT_DOWN)
        compact_down::run<D>(layout,list,index,a.down,act,base);
#else
        launchActivatedDown<D>(nullptr,list,a.down,act,base,Batch);
#endif
        if (record) {
            CHECK(cudaMemcpy(record+p*rankSize,base,Batch*rankSize*sizeof(float),cudaMemcpyDeviceToHost));
            checkGuard(base+Batch*rankSize);
#ifdef DOWN_ADDRESS
            checkGuard(recordFence);
#endif
#ifdef HOT_SIX
            checkGuard(guard);
#endif
#ifdef EIGHT_WINDOW
            if (big) checkGuard(reinterpret_cast<C>(a.scratch+panelBytes));
#endif
            checkGuard(reinterpret_cast<C>(a.scratch+bank));
        }
#ifdef SHARED_STRIP
        a.shared->finish(layout,p/Batch,record!=nullptr,input,base,act,coeff,scalar);
        if (record) {
            checkGuard(reinterpret_cast<C>(a.scratch+panelBytes));
            checkGuard(reinterpret_cast<C>(a.scratch+bank));
        }
#endif
#ifdef SHARED_CPU
        a.shared->finish(layout,input,base,act,p/Batch,record!=nullptr);
#endif
    }
}

template<int T, int D>
void measure(Weights &model, const vector<Byte> &trace, int l, int seed, bool capture) {
    Arena arena;
    arena.alloc(1024*MiB);
    auto pack = [&](const string &kind, int type) {
        auto t = model.a.tensors.at("blk."+std::to_string(l)+".ffn_"+kind+"_exps.weight");
        const int bytes = type==Q4K ? 144 : type==Q5K ? 176 : 210;
        require(t.type==type && t.bytes==size_t(256)*2048*512/256*bytes &&
                    t.rows==(kind=="down" ? 2048 : 512) && t.cols==(kind=="down" ? 512 : 2048),
                "unexpected weights");
        auto device = arena.get<Byte>(t.bytes);
        vector<Byte> cpu(t.bytes);
        if (type==Q6K) packSignedSix(cpu.data(),t.host,t.bytes/6720);
        else if (type==Q5K) packHostBlocks<true>(cpu.data(),t.host,t.bytes/176);
        else packHostBlocks<false>(cpu.data(),t.host,t.bytes/144);
        CHECK(cudaMemcpy(device,cpu.data(),t.bytes,cudaMemcpyHostToDevice));
        return device;
    };
    auto ids = arena.get<int>(positions*8);
    auto x = arena.get<float>(positions*2048);
    Layer a{pack("gate",T),pack("up",T),pack("down",D),x,ids,arena.get<Byte>(bank+fence*4)};
#if defined(PREPARED_SIX) && !defined(HOT_SIX)
    Arena workspace;
    prepared_six::init(workspace,a.down);
#endif
    CHECK(cudaMemset(a.scratch+bank,255,fence*4));
#ifdef SHARED_STRIP
    shared_strip::Probe companion(model,arena,l);
    a.shared=&companion;
#endif
#ifdef SHARED_CPU
    shared_cpu::Probe shared(model,arena,l,10);
    a.shared = &shared;
#endif
    vector<float> ref(positions*rankSize), test(positions*rankSize), input(positions*2048);
    vector<int> routes(positions*8);
    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
#ifdef TEN_WINDOW
    constexpr int starts[] = {0,67584,130816,172032,181248,-1,-2,-3,-4,-5,-6};
    constexpr int skew = 2560;
#elif defined(EIGHT_WINDOW)
    constexpr int starts[] = {0,67584,130816,172032,186368,-1,-2,-3,-4,-5,-6};
    constexpr int skew = 2048;
#else
    constexpr int skew = 1536;
#ifdef TRIPLE_GATE
    constexpr int starts[] = {0,68864,130816,174336,189184,-1,-2,-3,-4,-5,-6,-7};
#elif defined(QUAD_ROUTES)
    constexpr int starts[] = {0,68864,130816,174336,189184,-1,-2,-3,-4,-5,-6};
#else
    constexpr int starts[] = {0,68864,130816,174336,189184,-1,-2,-3,-4,-5};
#endif
#endif
#ifdef PAIRED_STAGE
    balanced_order::Clocks clocks;
    unsigned before = 0, after = 0;
#elif defined(BALANCED_GATE)
    stage_quads::Clocks clocks;
    unsigned before = 0, after = 0;
#endif
    for (int start : starts) {
        if (capture && start!=130816) continue;
        std::mt19937 rng(seed+l+start);
        for (auto &v : input) v = (int(rng()%20379)-10189)/3611.f;
        for (int i=0;i<positions;++i) {
            bool used[256] = {};
            for (int j=0;j<8;++j) {
                int k = i*8+j, slot = k%(skew*8);
                int n = start==-3 ? 1 : start==-4 ? 5 : start==-6 ? 29 : 13;
                int expert = start>=0 ? trace[(l*length+start)*8+k] : start==-1 ? j :
                    start==-2 || slot<256*n ? slot%256 :
                    start==-6 ? ((i/32)*8+j)%256 : ((i/16)*8+j)%256;
#ifdef TRIPLE_GATE
                // 192 experts receive 56 assignments each and 64 receive 24.
                if (start==-7) expert = slot<24*256 ? slot%256 : (slot-24*256)%192;
#endif
                require(!used[expert],"duplicate route");
                used[expert] = true;
                routes[k] = expert;
            }
        }
        CHECK(cudaMemcpy(ids,routes.data(),routes.size()*sizeof(int),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(x,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
#ifdef TEN_WINDOW
        constexpr int count = 2;
        constexpr int order[] = {8,10};
        strip<2048,T,D>(a,ref.data(),0,1);
        strip<2560,T,D>(a,test.data(),start,1);
        for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("missing reference rank");
        require(!memcmp(ref.data(),test.data(),ref.size()*4),"ten-chunk result mismatch");
        auto run = [&](int parts) {
            if (parts==10) strip<2560,T,D>(a,nullptr,0,1);
            else strip<2048,T,D>(a,nullptr,0,1);
        };
#elif defined(LINKED_GATE) || defined(SHARED_STRIP) || defined(DOWN_ADDRESS) || defined(SIX_PAIR) || defined(FOLDED_GATE)
        constexpr int count = 3;
        constexpr int order[] = {0,1,2};
        strip<2048,T,D>(a,ref.data(),start,0);
        for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("missing reference rank");
        for (int arm : {1,2}) {
            strip<2048,T,D>(a,test.data(),start,arm);
            require(!memcmp(ref.data(),test.data(),ref.size()*4),"ranked strip mismatch");
        }
        size_t free,total;
        CHECK(cudaMemGetInfo(&free,&total));
        require(free>=640*MiB,"strip replay headroom");
        auto run = [&](int arm) { strip<2048,T,D>(a,nullptr,0,arm); };
#elif defined(QUAD_DOWN)
        constexpr int count = 3;
        constexpr int order[] = {0,2,4};
        strip<2048,T,D>(a,ref.data(),start,0);
        for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("missing reference rank");
        for (int rows : {2,4}) {
            strip<2048,T,D>(a,test.data(),start,rows);
            require(!memcmp(ref.data(),test.data(),ref.size()*4),"Q6 down result mismatch");
        }
        auto run = [&](int rows) { strip<2048,T,D>(a,nullptr,0,rows); };
#elif defined(EIGHT_WINDOW)
        constexpr int count = 2;
        constexpr int order[] = {6,8};
        strip<1536,T,D>(a,ref.data(),0,1);
        strip<2048,T,D>(a,test.data(),start,1);
        for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("missing reference rank");
        require(!memcmp(ref.data(),test.data(),ref.size()*4),"eight-chunk result mismatch");
        auto run = [&](int parts) {
            if (parts==8) strip<2048,T,D>(a,nullptr,0,1);
            else strip<1536,T,D>(a,nullptr,0,1);
        };
#elif defined(COMPACT_DOWN)
        strip<1536,T,D>(a,ref.data(),start);
        for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("missing reference rank");
#if defined(BALANCED_GATE) || defined(SHARED_CPU)
        constexpr int count = 4;
        constexpr int order[] = {0,1,2,3};
#elif defined(STAGE_QUADS)
        constexpr int count = 5;
        constexpr int order[] = {0,1,2,3,4};
#elif defined(FORMAT_DOWN)
        constexpr int count = 2;
        constexpr int order[] = {0,1};
#elif defined(QUAD_ROUTES)
        constexpr int count = quad_routes::arms;
        constexpr int order[] = {0,1,2,3,4,5};
#else
        constexpr int count = 4;
        constexpr int order[] = {0,1,2,3};
#endif
        for (int arm=1;arm<count;++arm) {
            strip<1536,T,D>(a,test.data(),start,arm);
            require(!memcmp(ref.data(),test.data(),ref.size()*4),"compact down mismatch");
        }
#ifdef SHARED_GRAPH
        // Capture one real-size window at a time so every graph replay
        // can be checked independently, including the first half of the strip.
        shared_cpu::Graphs graphs;
        for (int arm : order) {
            for (int j=0;j<2;++j) {
                auto &exec = graphs.exec[arm][j];
                cudaGraph_t graph;
                CHECK(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
                strip<1536,T,D>(a,nullptr,0,arm,j);
                CHECK(cudaStreamEndCapture(cudaStreamPerThread,&graph));
                CHECK(cudaGraphInstantiate(&exec,graph,0));
                CHECK(cudaGraphDestroy(graph));
                CHECK(cudaMemset(a.scratch,255,bank));
                CHECK(cudaGraphLaunch(exec,cudaStreamPerThread));
                CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                F base = reinterpret_cast<F>(a.scratch);
                constexpr int words = 1536*rankSize;
                CHECK(cudaMemcpy(test.data(),base,words*4,cudaMemcpyDeviceToHost));
                require(!memcmp(ref.data()+j*words,test.data(),words*4),"captured rank mismatch");
                shared.verify(arm,j,base);
                checkGuard(reinterpret_cast<C>(a.scratch+bank));
            }
        }
        auto run = [&](int arm) {
            for (auto exec : graphs.exec[arm])
                CHECK(cudaGraphLaunch(exec,cudaStreamPerThread));
        };
#else
        auto run = [&](int arm) { strip<1536,T,D>(a,nullptr,0,arm); };
#endif
#else
        constexpr int count = 2;
        constexpr int order[] = {6,4};
        strip<1024,T,D>(a,ref.data(),start);
        strip<1536,T,D>(a,test.data(),start);
        for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("missing rank");
        require(!memcmp(ref.data(),test.data(),ref.size()*4),"six-chunk result mismatch");
        auto run = [&](int parts) {
            if (parts==4) strip<1024,T,D>(a);
            else strip<1536,T,D>(a);
        };
#endif
        auto report = [&](int pass,int parts,int order,float ms) {
#if defined(BALANCED_GATE) || defined(PAIRED_STAGE)
            printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%u,%u\n",seed,l,T==Q4K?4:5,D==Q5K?5:6,start,
                   int(ref.size()),pass,parts,order,ms,pass<0 ? 0 : before,pass<0 ? 0 : after);
#else
            printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f\n",seed,l,T==Q4K?4:5,D==Q5K?5:6,start,
                   int(ref.size()),pass,parts,order,ms);
#endif
        };
        if (capture) {
            CHECK(cudaProfilerStart());
#ifdef COMPACT_DOWN
            for (int arm : order) run(arm);
#else
            run(4);
            run(6);
#endif
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaProfilerStop());
        }
        if (capture || start<0) {
#ifdef COMPACT_DOWN
            for (int arm : order) report(-1,arm,arm,0);
#else
            report(-1,4,0,0);
            report(-1,6,1,0);
#endif
            continue;
        }
        // Each observation covers a whole strip. Include clear, list
        // construction, down, tail staging and host launch overhead.
#if defined(BALANCED_GATE) || defined(QUAD_DOWN) || defined(LINKED_GATE) || defined(SHARED_STRIP) || defined(DOWN_ADDRESS) || defined(SIX_PAIR) || defined(FOLDED_GATE)
        constexpr int passes = 12;
#else
        constexpr int passes = 10;
#endif
        for (int pass=-1;pass<passes;pass++) {
            for (int j=0;j<count;j++) {
#if defined(LINKED_GATE) || defined(SHARED_STRIP) || defined(DOWN_ADDRESS) || defined(SIX_PAIR) || defined(FOLDED_GATE)
                int cycle = (pass+seed)%6;
                int parts = (cycle/2+(cycle%2 ? 2-j : j))%3;
#elif defined(QUAD_DOWN)
                int parts = quad_down::choose(pass,j,seed);
#elif defined(BALANCED_GATE)
                int parts = stage_quads::choose(pass,j,seed);
                before = clocks.sm();
#else
                int parts = order[(pass+seed)%2 ? count-1-j : j];
#endif
#ifdef PAIRED_STAGE
                before = clocks.sm();
#endif
                CHECK(cudaEventRecord(begin));
                for (int rep=0;rep<3;rep++) run(parts);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
#if defined(BALANCED_GATE) || defined(PAIRED_STAGE)
                after = clocks.sm();
#endif
                float ms;
                CHECK(cudaEventElapsedTime(&ms,begin,end));
                if (pass>=0) report(pass,parts,j,ms/3);
            }
        }
        checkGuard(reinterpret_cast<C>(a.scratch+bank));
    }
#ifdef SHARED_CPU
    require(!shared.failed.load(),"worker error during timing");
#endif
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
}
}

int main(int argc, char **argv) try {
    require(argc==2 || argc==3,"usage: group_span seed [4|5]");
    int seed = std::stoi(argv[1]), bits = argc==3 ? std::stoi(argv[2]) : 0;
    require(seed>=5 && (!bits || bits==4 || bits==5),"arguments");
    size_t free,total;
    CHECK(cudaMemGetInfo(&free,&total));
    require(free>=23000*MiB,"GPU busy");
    Weights model("C:/models/Qwen4-35B-A3B");
    vector<Byte> trace(length*40*8);
    std::ifstream f("results/v64-route.bin",std::ios::binary);
    f.read(reinterpret_cast<char *>(trace.data()),trace.size());
    require(f.good() && f.peek()==EOF,"invalid route file");
#if defined(BALANCED_GATE) || defined(PAIRED_STAGE)
    puts("seed,layer,gate,down,start,exact,pass,arm,order,strip_ms,before_mhz,after_mhz");
#elif defined(COMPACT_DOWN)
    puts("seed,layer,gate,down,start,exact,pass,arm,order,strip_ms");
#else
    puts("seed,layer,gate,down,start,exact,pass,parts,order,strip_ms");
#endif
#if defined(QUAD_DOWN) || defined(SIX_PAIR)
    for (int l : {16,23,24,25,32,39}) {
        if (bits && l!=(bits==4?16:25)) continue;
        require(model.a.tensors.at("blk."+std::to_string(l)+".ffn_down_exps.weight").type==Q6K,"expected Q6_K");
        if (l<24) measure<Q4K,Q6K>(model,trace,l,seed,bits!=0);
        else measure<Q5K,Q6K>(model,trace,l,seed,bits!=0);
    }
#else
    for (int l : {2,7,16,23,24,25,32,39}) {
        if (bits && l!=(bits==4?2:25)) continue;
        auto down = model.a.tensors.at("blk."+std::to_string(l)+".ffn_down_exps.weight").type;
        if (l<24 && down==Q5K) measure<Q4K,Q5K>(model,trace,l,seed,bits!=0);
        else if (l<24) measure<Q4K,Q6K>(model,trace,l,seed,bits!=0);
        else if (down==Q5K) measure<Q5K,Q5K>(model,trace,l,seed,bits!=0);
        else measure<Q5K,Q6K>(model,trace,l,seed,bits!=0);
    }
#endif
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
