// Freeze one 40-layer block and replay it before any bank slot can be evicted.
// No saved target continuation is used to propose or emit tokens.
#include "../src/qsa.cuh"
#include "../src/kvfifo.cuh"
#include "../src/grouped.cuh"
#include "../src/decode.cuh"
#include <cuda_profiler_api.h>
#ifdef Q4_PAIRED_GATE
#include "paired_gate.cuh"
#endif
#ifdef Q4_MORE_GATE
#include "row_gate.cuh"
#endif
#ifdef Q4_DOWN_TILES
#include "down_variants.cuh"
#ifdef Q4_ROW_BENCH
#include "../src/row_down.cuh"
#ifdef Q4_PANEL_DOWN
#include "../src/panel_down.cuh"
#ifdef Q4_LEAN_DOWN
#include "lean_down.cuh"
#endif
#endif
#endif
constexpr int inputWidth=9216, outputWidth=9*2048, typeA=Q5K,typeB=Q6K;
#else
constexpr int inputWidth=2048, outputWidth=9216, typeA=Q4K,typeB=Q5K;
#endif
struct GateRows {
    float input[8 * inputWidth], expected[8 * outputWidth], result[8 * outputWidth];
#if defined(Q4_INPUT_GATE) || defined(Q4_PACKED_DOWN)
    alignas(16) float packed[8 * inputWidth];
#endif
    int slots[64], peers[64];
};
struct CapturedGate {
    Bank bank;
    B gate, up;
};
static CapturedGate layers[40];
static GateRows *recorded;
#ifdef Q4_DOWN_TILES
static bool firstFormat(const Bank &bank) {return bank.down==720896;}
static void recordDown(int layer, cudaStream_t s, Bank bank, B down, C input, C routed, C shared,
                       const int *slots, const int *peers, int b) {
    if (!recorded) return;
    auto p=recorded+layer;
    layers[layer]={bank,down,down};
    CHECK(cudaMemcpyAsync(p->input,input,b*9216*4,cudaMemcpyDeviceToDevice,s));
    CHECK(cudaMemcpyAsync(p->slots,slots,b*8*4,cudaMemcpyDeviceToDevice,s));
    CHECK(cudaMemcpyAsync(p->peers,peers,b*8*4,cudaMemcpyDeviceToDevice,s));
    CHECK(cudaMemcpyAsync(p->expected,routed,b*8*2048*4,cudaMemcpyDeviceToDevice,s));
    CHECK(cudaMemcpyAsync(p->expected+b*8*2048,shared,b*2048*4,cudaMemcpyDeviceToDevice,s));
}
#define Q4_TEST_DOWN_CAPTURE recordDown
#else
static bool firstFormat(const Bank &bank) {return bank.gate==589824;}
static void recordGate(int layer, cudaStream_t s, Bank bank, B g, B u, C input, C expected,
                       const int *slots, const int *peers, int b) {
    if (!recorded) return;
    auto p = recorded + layer;
    layers[layer] = {bank,g,u};
    CHECK(cudaMemcpyAsync(p->input,input,b*2048*4,cudaMemcpyDeviceToDevice,s));
    CHECK(cudaMemcpyAsync(p->slots,slots,b*8*4,cudaMemcpyDeviceToDevice,s));
    if (peers) CHECK(cudaMemcpyAsync(p->peers,peers,b*8*4,cudaMemcpyDeviceToDevice,s));
    CHECK(cudaMemcpyAsync(p->expected,expected,b*9216*4,cudaMemcpyDeviceToDevice,s));
}
#ifdef Q4_SHORT_GATE
#define Q4_SCALAR_CAPTURE recordGate
#define Q4_TEST_GATE_CAPTURE recordGate
#elif defined(Q4_SINGLE_TILES)
#define Q4_SCALAR_CAPTURE recordGate
#else
#define Q4_TEST_GATE_CAPTURE recordGate
#endif
#endif
#include "../src/fixture.h"
#ifdef Q4_PLANAR
#include "planar_gate.cuh"
#endif
#ifdef Q4_SIX_TUNE
#include "recode_bank.cuh"
#endif

#ifdef Q4_PACKED_DOWN
// Reorder only the routed activations. Leave the Q8 shared expert canonical.
// The second half of each token is scratch which no down projection reads.
__global__ void packDownRows(C input, float4 *out) {
    int j = blockIdx.x * 128 + threadIdx.x;
    int start = blockIdx.y * 9216;
    C x = input + start;
    if (j < 1024) {
        x += (j / 32) * 128 + j % 32;
        out[start / 4 + j] = make_float4(x[0], x[32], x[64], x[96]);
    } else {
        out[start / 4 + j] = reinterpret_cast<const float4 *>(x)[j];
    }
}
#endif

template<int Type> void launchGate(int l,int b,int arm,cudaStream_t s) {
    auto p = recorded + l;
    auto h = layers[l];
#ifdef Q4_STRIPED_GATE
    const int stripe = arm ? (1 << (2 * arm)) : 128;
    const int groups = b == 2 && Type != Q4K ? b : b/2;
    dim3 grid(stripe, 8*b+groups, 128/stripe);
    auto launch = [&](auto mode) {
        constexpr bool four = Type == Q4K;
        constexpr int finish = four ? 2 : 0;
        constexpr int shift = decltype(mode)::value;
        if (b == 2)
            tiledGate<Type,128,8,(four?4:8),17,(four?2:1),shift+(four?1:0),8,finish,0,false,true>
                <<<grid,128,0,s>>>(h.bank,h.gate,h.up,p->input,p->result,p->slots,p->peers,8*b);
        else
            tiledGate<Type,128,8,8,17,2,shift+2,8,finish,0,true,false,true>
                <<<grid,128,0,s>>>(h.bank,h.gate,h.up,p->packed,p->result,p->slots,p->peers,8*b);
    };
    if (arm) launch(std::integral_constant<int,10>{});
    else launch(std::integral_constant<int,0>{});
#elif defined(Q4_SHORT_GATE)
    constexpr int scalar = Type == Q4K ? 4 : 8;
    constexpr int wide = Type == Q4K ? 4 : 2;
    constexpr int finish = Type == Q4K ? 2 : 0;
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots
    if (b == 1) {
        #define TRY(ID,K,U,M) case ID: singleGate<Type,128,K,U,M><<<1152,128,0,s>>>(ARGS);break
        switch (arm) {
            TRY(0,8,scalar,5);
            TRY(1,8,scalar,17);
            TRY(2,8,1,17);
            TRY(3,8,2,17);
            TRY(4,8,(Type==Q4K?8:4),17);
            TRY(5,7,scalar,17);
            TRY(6,9,scalar,17);
            TRY(7,10,scalar,17);
            TRY(8,6,scalar,17);
            TRY(9,8,scalar,16);
            TRY(10,8,scalar,18);
            TRY(11,8,scalar,20);
            TRY(12,8,scalar,21);
            TRY(13,8,scalar,12);
        }
        #undef TRY
        return;
    }
    // A distinct expert occurs at most once per position. For two positions
    // only the singleton and pair branches are reachable.
    #define DOT(K,U,M,G,O,F,T,P) \
        tiledGate<Type,128,K,U,M,G,O,8,F,T,false,P> \
            <<<dim3(128,8*b+(b+G-1)/G),128,0,s>>>(ARGS,p->peers,8*b)
    #define SHORT(ID,K,U,M,G,O,F) case ID: \
        if (b==2) DOT(K,U,M,G,O,F,0,true); else DOT(K,U,M,G,O,F,1,false); break
    switch (arm) {
        case 0:
            if (b==2) tiledGate<Type,128,8,wide,5,1,0,4,finish>
                <<<dim3(128,9*b),128,0,s>>>(ARGS,p->peers,8*b);
            else tiledGate<Type,128,8,wide,5,1,0,4,finish,1>
                <<<dim3(128,9*b),128,0,s>>>(ARGS,p->peers,8*b);
            break;
        SHORT(1,8,wide,17,1,0,finish);
        SHORT(2,8,1,17,1,0,finish);
        SHORT(3,8,(Type==Q4K?2:4),17,1,0,finish);
        SHORT(4,8,8,17,1,0,finish);
        SHORT(5,8,wide,17,2,2,finish);
        SHORT(6,8,wide,17,2,0,finish);
        SHORT(7,8,wide,17,2,1,finish);
        SHORT(8,8,wide,17,3,1,finish);
        SHORT(9,8,wide,17,3,2,finish);
        SHORT(10,7,wide,17,1,0,finish);
        SHORT(11,9,wide,17,1,0,finish);
        SHORT(12,8,wide,17,1,0,(Type==Q4K?0:2));
        SHORT(13,8,wide,5,1,0,finish);
    }
    #undef SHORT
    #undef DOT
    #undef ARGS
#elif defined(Q4_INPUT_GATE)
    // Arms 1..6 omit packing to isolate the gate. Their matching arms 7..12
    // include packing inside the timed graph. Arm 13 also skips duplicate rows.
    constexpr int unroll = Type == Q4K ? 4 : 2;
    if (arm >= 7)
        packInputs<<<dim3(4,b),128,0,s>>>(p->input,reinterpret_cast<float4 *>(p->packed),2048,2048);
#ifdef Q4_FORCE_INPUT
    constexpr bool vectorLoad = true;
#else
    constexpr bool vectorLoad = false;
#endif
    #define INPUT_CASE(ID, K, U, TRIPLE) case ID: \
        tiledGate<Type,128,K,U,17,2,2,8,(Type==Q4K?2:0),TRIPLE,(ID!=0),false,(ID!=0 && vectorLoad)> \
            <<<dim3(128,8*b+(b+1)/2),128,0,s>>>(h.bank,h.gate,h.up,ID?p->packed:p->input, \
                                                 p->result,p->slots,p->peers,8*b); break
    switch (arm) {
        INPUT_CASE(0,8,unroll,0);
        case 7: INPUT_CASE(1,8,unroll,0);
        case 8: INPUT_CASE(2,8,(Type==Q4K?2:4),0);
        case 9: INPUT_CASE(3,8,1,0);
        case 10: INPUT_CASE(4,7,unroll,0);
        case 11: INPUT_CASE(5,9,unroll,0);
        case 12: INPUT_CASE(6,8,8,0);
        INPUT_CASE(13,8,unroll,2);
    }
    #undef INPUT_CASE
#elif defined(Q4_PAIRED_GATE)
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots,p->peers,8*b
    #define TRY(ID,T,K,U,J,A) case ID: \
        pairedGate<Type,T,K,U,J,A><<<dim3(32768/T,8*b+(b+1)/2),T,0,s>>>(ARGS); break
    switch (arm) {
        case 0:
            tiledGate<Type,128,8,(Type==Q4K?4:2),17,2,2,8,(Type==Q4K?2:0)>
                <<<dim3(128,8*b+(b+1)/2),128,0,s>>>(ARGS);
            break;
        TRY(1,128,8,2,false,true);
        TRY(2,128,8,4,false,true);
        TRY(3,128,8,8,false,true);
        TRY(4,128,8,4,true,true);
        TRY(5,128,9,4,true,true);
        TRY(6,128,10,4,true,true);
        TRY(7,128,10,2,true,true);
        TRY(8,128,8,4,true,false);
        TRY(9,256,4,4,true,true);
        TRY(10,256,5,4,true,true);
        TRY(11,256,4,2,false,false);
        TRY(12,128,9,2,false,false);
        TRY(13,128,7,8,true,true);
        default: throw std::runtime_error("invalid paired gate experiment");
    }
#elif defined(Q4_PLANAR)
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots,p->peers,8*b
    #define TRY(ID,K,U,M) case ID: \
        if(b>=4) planarGate<Type,K,U,M,2><<<dim3(128,8*b+(b+1)/2),128,0,s>>>(ARGS); \
        else planarGate<Type,K,U,M,1><<<dim3(128,9*b),128,0,s>>>(ARGS); break
    switch(arm) {
        case 0:
            if(b>=4) tiledGate<Type,128,8,2,5,2,2,8><<<dim3(128,8*b+(b+1)/2),128,0,s>>>(ARGS);
            else tiledGate<Type,128,8,2,5><<<dim3(128,9*b),128,0,s>>>(ARGS);
            break;
        TRY(1,8,1,5);
        TRY(2,8,2,5);
        TRY(3,8,4,5);
        TRY(4,7,2,5);
        TRY(5,6,2,5);
        TRY(6,6,4,5);
        TRY(7,9,1,5);
        TRY(8,9,2,5);
        TRY(9,10,1,5);
        TRY(10,10,2,5);
        TRY(11,8,2,7);
        TRY(12,8,2,6);
        TRY(13,8,2,3);
    }
#elif defined(Q4_WIDE_GATE)
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots,p->peers,8*b
    #define TRY(ID,K,U,M) case ID: \
        tiledGate<Type,128,K,U,M,2,2,8,(Type==Q4K?2:0)><<<dim3(128,8*b+(b+1)/2),128,0,s>>>(ARGS); break
    constexpr int baseline = Type == Q4K ? 4 : 2;
    switch (arm) {
#ifdef Q4_LANE_SCALE
        TRY(0,8,baseline,17);
        TRY(1,8,baseline,22);
        TRY(2,8,baseline,23);
        TRY(3,8,baseline,24);
        TRY(4,8,baseline,25);
        TRY(5,8,baseline,26);
        TRY(6,8,baseline,27);
        TRY(7,8,(Type==Q4K?2:4),22);
        TRY(8,8,(Type==Q4K?2:4),23);
        TRY(9,8,1,22);
        TRY(10,8,1,23);
        TRY(11,7,baseline,22);
        TRY(12,7,baseline,23);
        TRY(13,9,baseline,23);
#else
        TRY(0,8,baseline,5);
#ifdef Q4_PERM_GATE
        TRY(1,8,baseline,16);
        TRY(2,8,baseline,17);
        TRY(3,8,baseline,18);
        TRY(4,8,baseline,19);
        TRY(5,8,baseline,20);
        TRY(6,8,baseline,21);
        TRY(7,8,(Type==Q4K?2:4),17);
        TRY(8,8,(Type==Q4K?2:4),20);
        TRY(9,8,1,17);
        TRY(10,8,1,20);
        TRY(11,7,baseline,17);
        TRY(12,7,baseline,20);
        TRY(13,8,8,17);
#else
        TRY(1,8,baseline,12);
        TRY(2,8,baseline,13);
        TRY(3,8,baseline,(Type==Q4K?14:15));
        TRY(4,8,1,12);
        TRY(5,8,(Type==Q4K?2:4),12);
        TRY(6,8,8,12);
        TRY(7,7,baseline,12);
        TRY(8,9,baseline,12);
        TRY(9,8,1,13);
        TRY(10,8,(Type==Q4K?2:4),13);
        TRY(11,8,8,13);
        TRY(12,7,baseline,13);
        TRY(13,9,baseline,13);
#endif
#endif
        default: throw std::runtime_error("invalid gate experiment");
    }
#elif defined(Q4_REDUCE_GATE)
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots,p->peers,8*b
    #define TRY(ID,K,U,F) case ID: \
        if(b>=4) tiledGate<Type,128,K,U,5,2,2,8,F><<<dim3(128,8*b+(b+1)/2),128,0,s>>>(ARGS); \
        else tiledGate<Type,128,K,U,5,1,0,4,F><<<dim3(128,9*b),128,0,s>>>(ARGS); break
    switch(arm) {
        TRY(0,8,2,0);
        TRY(1,8,2,1);
        TRY(2,8,2,2);
        TRY(3,8,2,3);
        TRY(4,7,2,1);
        TRY(5,7,2,2);
        TRY(6,7,2,3);
        TRY(7,9,2,1);
        TRY(8,9,2,2);
        TRY(9,8,1,1);
        TRY(10,8,1,2);
        TRY(11,8,4,1);
        TRY(12,8,4,2);
        TRY(13,6,2,2);
    }
#elif defined(Q4_BIAS_SINGLE)
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots
    #define TRY(ID,K,U,M) case ID: singleGate<Type,128,K,U,M><<<1152,128,0,s>>>(ARGS);break
    switch(arm) {
        TRY(0,8,(Type==Q4K?4:8),3);
        TRY(1,8,1,5);
        TRY(2,8,2,5);
        TRY(3,8,4,5);
        TRY(4,8,8,5);
        TRY(5,8,2,6);
        TRY(6,8,4,6);
        TRY(7,8,8,6);
        TRY(8,8,2,7);
        TRY(9,8,4,7);
        TRY(10,8,8,7);
        TRY(11,7,4,5);
        TRY(12,6,4,5);
        TRY(13,9,4,5);
    }
#elif defined(Q4_BIAS_GATE)
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots,p->peers,8*b
    #define TRY(ID,K,U,M) case ID: \
        if(b>=4) tiledGate<Type,128,K,U,M,2,2,8><<<dim3(128,8*b+(b+1)/2),128,0,s>>>(ARGS); \
        else tiledGate<Type,128,K,U,M><<<dim3(128,9*b),128,0,s>>>(ARGS); break
    switch(arm) {
        TRY(0,8,1,3);
        TRY(1,8,1,4);
        TRY(2,8,1,5);
        TRY(3,8,1,6);
        TRY(4,8,1,7);
        TRY(5,8,1,8);
        TRY(6,8,1,9);
        TRY(7,8,1,10);
        TRY(8,8,1,11);
        TRY(9,7,1,5);
        TRY(10,7,1,6);
        TRY(11,8,2,5);
        TRY(12,8,2,6);
        TRY(13,6,1,6);
    }
#elif defined(Q4_MORE_GATE)
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots,p->peers,8*b
    #define TRY(ID,T,K,R,U,M) case ID: rowGate<Type,T,K,R,U,M><<<dim3(16384/(T*R),8*b+(b+1)/2),T,0,s>>>(ARGS);break
    switch(arm) {
        case 0:
            if(b>=4) tiledGate<Type,128,8,1,3,2,2,8><<<dim3(128,8*b+(b+1)/2),128,0,s>>>(ARGS);
            else tiledGate<Type,128,8,1,3><<<dim3(128,9*b),128,0,s>>>(ARGS);
            break;
        TRY(1,128,8,2,1,3);
        TRY(2,128,7,2,1,3);
        TRY(3,128,6,2,1,3);
        TRY(4,128,5,2,1,3);
        TRY(5,128,4,2,1,3);
        TRY(6,128,6,2,2,3);
        TRY(7,128,5,2,2,3);
        TRY(8,128,4,2,2,3);
        TRY(9,128,5,4,1,3);
        TRY(10,128,4,4,1,3);
        TRY(11,64,12,2,1,3);
        TRY(12,128,5,2,1,0);
        TRY(13,128,6,2,1,0);
    }
#elif defined(Q4_LEAN_DOWN)
    constexpr int K = Type == Q5K ? 7 : 5;
    #define ARGS h.bank,h.gate,p->input,p->result,p->result+b*8*2048,p->slots,p->peers,8*b
    #define TRY(ID,T,B,R,D,G,H,U) case ID: \
        leanDown<Type,T,B,R,D,G,H,U><<<dim3(16384/T,8*b+(b+G-1)/G),T,0,s>>>(ARGS); break
    switch (arm) {
    case 0:
        launchPanelDown(s,h.bank,h.gate,p->input,p->result,p->result+b*8*2048,p->slots,p->peers,b);
        break;
    TRY(1,128,K,4,4,4,0,2);
    TRY(2,128,K,4,4,4,1,1);
    TRY(3,128,K+1,4,4,4,1,1);
    TRY(4,128,K,2,4,4,1,2);
    TRY(5,128,K+1,2,4,4,1,2);
    TRY(6,128,K+1,2,4,4,1,1);
    TRY(7,128,K+1,2,2,2,1,1);
    TRY(8,128,K+2,2,2,2,1,1);
    TRY(9,64,2*K,4,4,4,1,2);
    TRY(10,64,2*K+1,4,4,4,1,1);
    TRY(11,64,2*K+1,2,4,4,1,2);
    TRY(12,256,(K+1)/2,4,4,4,1,1);
    TRY(13,256,(K+1)/2,2,4,4,1,2);
    }
#elif defined(Q4_PACKED_DOWN)
    constexpr bool five = Type == Q5K;
    constexpr int Blocks = five ? 7 : 5;
    if (arm == 0) {
        launchPanelDown(s,h.bank,h.gate,p->input,p->result,p->result+b*8*2048,p->slots,p->peers,b);
        return;
    }
    if (arm >= 7 && arm <= 12) {
        packDownRows<<<dim3(9,b),128,0,s>>>(p->input,reinterpret_cast<float4 *>(p->packed));
        arm -= 6;
    }
    #define ARGS h.bank,h.gate,p->packed,p->result,p->result+b*8*2048,p->slots,p->peers,8*b
    #define PANEL(K,G,O,T,U,M) panelDown<Type,K,(five ? 17 : M),G,O,4,T,true,U> \
        <<<dim3(128,8*b+(b+G-1)/G),128,0,s>>>(ARGS)
    #define TRY(ID,K,G,O,T,U,M) case ID: PANEL(K,G,O,T,U,M); break
    switch (arm) {
    case 1:
        if (five && b != 3 && b != 4) { PANEL(Blocks,2,0,0,2,14); }
        else if (!five && b == 2) { PANEL(Blocks,2,1,0,2,14); }
        else { PANEL(Blocks,4,1,2,2,14); }
        break;
    TRY(2,Blocks,2,1,2,2,14);
    TRY(3,Blocks,4,1,0,2,14);
    TRY(4,Blocks+1,4,1,2,2,14);
    TRY(5,Blocks-1,4,1,2,2,14);
    TRY(6,Blocks,4,1,2,1,14);
    TRY(13,Blocks,4,1,2,2,15);
    }
    #undef PANEL
#elif defined(Q4_PANEL_DOWN)
    #define ARGS h.bank,h.gate,p->input,p->result,p->result+b*8*2048,p->slots,p->peers,8*b
    #define TRY(ID,G,O,U,K,M,T) case ID: \
        panelDown<Type,K,(Type==Q5K ? M : 14),G,O,U,T> \
            <<<dim3(128,8*b+(b+G-1)/G),128,0,s>>>(ARGS); break
    constexpr int Blocks = Type==Q5K ? 7 : 5;
    switch (arm) {
    case 0:
        if (b==3)
            rowDown<Type,128,Blocks,2,(Type==Q5K ? 5 : 14),4,0,2,4,1><<<dim3(128,9*b),128,0,s>>>(ARGS);
        else
            rowDown<Type,128,Blocks,2,(Type==Q5K ? 5 : 14),4,0,2><<<dim3(128,9*b),128,0,s>>>(ARGS);
        break;
#ifdef Q4_PANEL_TUNE
    // Triple mode 2 checks whether a leader has three or four real routes.
    TRY(1,2,0,4,Blocks,5,0);
    TRY(2,2,1,4,Blocks,5,0);
    TRY(3,4,2,4,Blocks,5,0);
    TRY(4,2,0,4,Blocks,17,0);
    TRY(5,2,0,4,Blocks,17,2);
    TRY(6,4,0,4,Blocks,17,0);
    TRY(7,4,1,4,Blocks,17,0);
    TRY(8,4,1,2,Blocks,17,0);
    TRY(9,4,1,4,Blocks,17,2);
    TRY(10,4,2,4,Blocks,17,2);
    TRY(11,4,0,2,Blocks,17,0);
    TRY(12,2,0,2,Blocks,17,0);
    TRY(13,2,1,4,Blocks,17,2);
#else
    TRY(1,1,0,4,Blocks,5,0);
    TRY(2,1,2,4,Blocks,5,0);
    TRY(3,2,0,4,Blocks,5,0);
    TRY(4,2,1,4,Blocks,5,0);
    TRY(5,2,2,4,Blocks,5,0);
    TRY(6,2,2,2,Blocks,5,0);
    TRY(7,4,2,4,Blocks,5,0);
    TRY(8,4,2,2,Blocks,5,0);
    TRY(9,2,2,4,Blocks,17,2);
    TRY(10,2,2,4,Blocks,17,0);
    TRY(11,2,2,4,6,17,0);
    TRY(12,2,2,4,8,17,0);
    TRY(13,4,2,4,6,17,0);
#endif
    }
#elif defined(Q4_FINISH)
    #define ARGS h.bank,h.gate,p->input,p->result,p->result+b*8*2048,p->slots,p->peers,8*b
    #define TRY(ID,K,U,F,Q) case ID: rowDown<Type,128,K,U,(Type==Q5K?5:14),4,0,F,Q><<<dim3(128,9*b),128,0,s>>>(ARGS);break
    switch(arm) {
        TRY(0,(Type==Q5K?6:5),2,0,4);
        TRY(1,(Type==Q5K?6:5),2,1,4);
        TRY(2,(Type==Q5K?6:5),2,2,4);
        TRY(3,(Type==Q5K?6:5),2,3,4);
        TRY(4,(Type==Q5K?6:5),2,4,4);
        TRY(5,6,2,2,4);
        TRY(6,7,2,2,4);
        TRY(7,5,2,2,4);
        TRY(8,6,2,0,2);
        TRY(9,7,2,0,2);
        TRY(10,7,2,2,2);
        TRY(11,6,2,2,2);
        TRY(12,7,2,1,2);
        TRY(13,6,1,2,4);
    }
#elif defined(Q4_SIX_TUNE)
    #define ARGS h.bank,h.gate,p->input,p->result,p->result+b*8*2048,p->slots,p->peers,8*b
    #define TRY(ID,K,U,M,Q,R) case ID: rowDown<Type,128,K,U,(Type==Q5K?Q:M),R,0><<<dim3(512/R,9*b),128,0,s>>>(ARGS);break
    switch(arm) {
        TRY(0,5,2,3,3,4);
        TRY(1,5,2,12,5,4);
        TRY(2,5,2,13,6,4);
        TRY(3,5,2,14,7,4);
        TRY(4,5,2,15,8,4);
        TRY(5,6,2,15,5,4);
        TRY(6,4,2,15,5,4);
        TRY(7,5,1,15,5,4);
        TRY(8,6,1,15,5,4);
        TRY(9,6,2,15,5,2);
        TRY(10,7,2,15,5,2);
        TRY(11,8,2,15,5,2);
        TRY(12,4,1,14,5,4);
        TRY(13,4,2,14,7,4);
    }
#elif defined(Q4_ROW_BENCH)
    #define ARGS h.bank,h.gate,p->input,p->result,p->result+b*8*2048,p->slots,p->peers,8*b
    #define TRY(ID,T,BK,U,M,R,S) case ID: rowDown<Type,T,BK,U,M,R,S><<<dim3(65536/(T*R),9*b),T,0,s>>>(ARGS); break
    switch (arm) {
        case 0: pairedDown<Type,false,true,Type==Q5K><<<dim3(512,9*b),128,0,s>>>(ARGS);break;
#ifdef Q4_ROW_TUNE
        TRY(1,128,6,2,3,2,0);
        TRY(2,128,4,1,3,4,0);
        TRY(3,128,7,2,3,2,0);
        TRY(4,128,5,2,3,2,0);
        TRY(5,128,6,2,0,2,0);
        TRY(6,128,6,2,2,2,0);
        TRY(7,64,12,2,3,2,0);
        TRY(8,256,3,2,3,2,0);
        TRY(9,128,6,1,3,4,0);
        TRY(10,128,5,1,3,4,0);
        TRY(11,128,4,2,3,4,0);
        TRY(12,128,5,2,3,4,0);
        TRY(13,128,5,1,0,4,0);
#else
        TRY(1,128,8,1,0,2,0);
        TRY(2,128,8,1,3,2,0);
        TRY(3,128,6,1,3,2,0);
        TRY(4,128,4,1,3,2,0);
        TRY(5,128,6,2,3,2,0);
        TRY(6,128,4,1,3,4,0);
        TRY(7,128,8,1,3,1,0);
        TRY(8,128,8,1,3,1,8);
        TRY(9,128,8,1,3,1,32);
        TRY(10,128,8,1,3,1,128);
        TRY(11,128,8,1,3,2,8);
        TRY(12,128,8,1,3,2,32);
        TRY(13,128,8,1,3,2,128);
#endif
    }
#elif defined(Q4_SHARED_BENCH)
#ifdef Q4_DOWN_TILES
    #define ARGS h.bank,h.gate,p->input,p->result,p->result+b*8*2048,p->slots,p->peers,8*b
    #define TRY(ID,G,O,U) case ID: pairedDown<Type,false,true,Type==Q5K,false,false,G,O,U><<<dim3(512,8*b+(b+G-1)/G),128,0,s>>>(ARGS); break
#else
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots,p->peers,8*b
    #define TRY(ID,G,O,U) case ID: tiledGate<Type,128,8,1,3,G,O,U><<<dim3(128,8*b+(b+G-1)/G),128,0,s>>>(ARGS); break
#endif
    switch (arm) {
        TRY(0,1,0,4);
        TRY(1,1,1,4);
        TRY(2,1,2,4);
        TRY(3,2,0,4);
        TRY(4,2,1,4);
        TRY(5,2,2,4);
        TRY(6,2,1,2);
        TRY(7,2,2,2);
        TRY(8,2,1,8);
        TRY(9,2,2,8);
        TRY(10,4,0,2);
        TRY(11,4,1,2);
        TRY(12,4,2,2);
        TRY(13,4,1,4);
    }
#elif defined(Q4_DOWN_TILES)
    #define ARGS h.bank,h.gate,p->input,p->result,p->result+b*8*2048,p->slots,p->peers,8*b
    #define TRY(ID,T,BK,U,M) case ID: testDown<Type,T,BK,U,M><<<dim3(65536/T,9*b),T,0,s>>>(ARGS); break
    switch(arm) {
        case 0:
            pairedDown<Type,false,true,Type==Q5K><<<dim3(512,9*b),128,0,s>>>(ARGS);
            break;
        TRY(1,128,8,2,0);
        TRY(2,128,8,2,1);
        TRY(3,128,8,2,2);
        TRY(4,128,8,2,3);
        TRY(5,128,8,1,0);
        TRY(6,128,8,1,1);
        TRY(7,128,8,1,2);
        TRY(8,128,8,1,3);
        TRY(9,64,16,1,3);
        TRY(10,256,4,1,3);
        TRY(11,128,9,2,3);
        TRY(12,128,10,2,3);
        TRY(13,128,1,2,3);
    }
#elif defined(Q4_SINGLE_TILES)
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots
    #define TRY(ID,T,BK,U,M) case ID: singleGate<Type,T,BK,U,M><<<147456/T,T,0,s>>>(ARGS); break
    switch (arm) {
        case 0: upActivation<Type,true,4,false,4,false,Type==Q5K><<<2304,128,0,s>>>(ARGS); break;
        TRY(1,128,8,1,3);
        TRY(2,128,8,2,3);
        TRY(3,128,8,4,3);
        TRY(4,128,8,8,3);
        TRY(5,128,1,2,3);
        TRY(6,128,1,4,3);
        TRY(7,64,16,2,3);
        TRY(8,64,16,1,3);
        TRY(9,256,4,2,3);
        TRY(10,128,9,1,3);
        TRY(11,128,8,1,0);
        TRY(12,128,8,2,0);
        TRY(13,128,8,4,0);
    }
#else
    #define ARGS h.bank,h.gate,h.up,p->input,p->result,p->slots,p->peers,8*b
    #define TRY(ID,T,BK,U,M) case ID: tiledGate<Type,T,BK,U,M><<<dim3(16384/T,9*b),T,0,s>>>(ARGS); break
    switch (arm) {
        case 0: dualRoutes<Type><<<dim3(128,9*b),128,0,s>>>(ARGS); break;
        TRY(1,64,1,1,0);
        TRY(2,128,9,1,0);
        TRY(3,128,10,1,0);
        TRY(4,256,1,1,0);
        TRY(5,128,1,2,0);
        TRY(6,128,8,2,0);
        TRY(7,128,8,1,1);
        TRY(8,128,8,1,2);
        TRY(9,128,8,1,3);
        TRY(10,128,7,1,1);
        TRY(11,128,1,1,1);
        TRY(12,128,1,1,3);
        TRY(13,128,1,1,0);
    }
#endif
    #undef TRY
    #undef ARGS
}
#ifdef Q4_STRIPED_GATE
#include "striped_gate.cuh"
#endif
static void measureGates(int b,int offset,int profile) {
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    auto copy = std::make_unique<GateRows[]>(40);
#ifdef Q4_PACKED_DOWN
    for (int l=0;l<40;l++)
        packDownRows<<<dim3(9,b),128,0,s>>>(recorded[l].input,reinterpret_cast<float4 *>(recorded[l].packed));
#elif defined(Q4_INPUT_GATE)
    for (int l=0;l<40;l++)
        packInputs<<<dim3(4,b),128,0,s>>>(recorded[l].input,reinterpret_cast<float4 *>(recorded[l].packed),
                                           2048,2048);
#endif
    for (int type : {typeA,typeB}) {
        int count = 0;
        for (auto h : layers) {
            require(h.bank.base && h.gate && h.up,"capture missing");
            count += firstFormat(h.bank) == (type == typeA);
        }
        require(count>0,"expected both bank formats");
#ifdef Q4_STRIPED_GATE
        constexpr int arms = 4;
#else
        constexpr int arms = 14;
#endif
#if defined(Q4_PANEL_DOWN) || defined(Q4_PAIRED_GATE) || defined(Q4_LANE_SCALE) || defined(Q4_INPUT_GATE) || defined(Q4_SHORT_GATE)
        if (profile >= 0 && std::getenv("Q4_PROFILE_ARM")) {
            profile = std::stoi(std::getenv("Q4_PROFILE_ARM"));
            require(profile >= 0 && profile < arms, "invalid replay arm");
        }
#endif
        cudaGraphExec_t exec[arms] = {};
#ifdef Q4_PLANAR
        bool encoded=false;
        auto format=[&](bool next) {
            if(next==encoded) return;
            for(int l=0;l<40;l++) if(firstFormat(layers[l].bank)==(type==typeA)) {
                auto bank=layers[l].bank;
                if(next) convertGateRows<true><<<dim3(512,b*8,2),256,0,s>>>(bank,recorded[l].slots);
                else convertGateRows<false><<<dim3(512,b*8,2),256,0,s>>>(bank,recorded[l].slots);
            }
            CHECK(cudaStreamSynchronize(s));
            encoded=next;
        };
#elif defined(Q4_SIX_TUNE)
        bool encoded=false;
        auto format=[&](bool next) {
            if(type!=Q6K || next==encoded) return;
            for(int l=0;l<40;l++) if(!firstFormat(layers[l].bank)) {
                auto bank=layers[l].bank;
                require(bank.down==860160,"six-bit plane size");
                if(next) convertRows<true><<<dim3(512,b*8),256,0,s>>>(bank,recorded[l].slots);
                else convertRows<false><<<dim3(512,b*8),256,0,s>>>(bank,recorded[l].slots);
            }
            CHECK(cudaStreamSynchronize(s));
            encoded=next;
        };
#endif
        for (int arm=0;arm<arms;arm++) {
#ifndef Q4_STRIPED_GATE
            if (profile>=0 && arm!=profile) continue;
#endif
#if defined(Q4_SIX_TUNE) || defined(Q4_PLANAR)
            format(arm!=0);
#endif
            cudaGraph_t graph;
            CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            for (int l=0;l<40;l++) {
                if (type==typeA && firstFormat(layers[l].bank)) launchGate<typeA>(l,b,arm,s);
                if (type==typeB && !firstFormat(layers[l].bank)) launchGate<typeB>(l,b,arm,s);
            }
            CHECK(cudaStreamEndCapture(s,&graph));
            CHECK(cudaGraphInstantiate(&exec[arm],graph,0));
            CHECK(cudaGraphDestroy(graph));
            for(int l=0;l<40;l++)
                CHECK(cudaMemsetAsync(recorded[l].result,255,sizeof(recorded[l].result),s));
            CHECK(cudaGraphLaunch(exec[arm],s));
            CHECK(cudaStreamSynchronize(s));
            CHECK(cudaMemcpy(copy.get(),recorded,40*sizeof(GateRows),cudaMemcpyDeviceToHost));
            for(int l=0;l<40;l++) {
                if (firstFormat(layers[l].bank)!=(type==typeA)) continue;
#ifdef Q4_DOWN_TILES
                require(!memcmp(copy[l].result,copy[l].expected,b*outputWidth*4),"down mismatch");
#else
                for (int t=0;t<b;t++)
                    require(!memcmp(copy[l].result+t*9216,copy[l].expected+t*9216,4608*4),"gate mismatch");
#endif
            }
        }
#ifdef Q4_STRIPED_GATE
        stripeMargin();
#endif
        if (profile>=0) {
#ifdef Q4_STRIPED_GATE
            saveStripe(type, b);
#else
            CHECK(cudaProfilerStart());
            CHECK(cudaGraphLaunch(exec[profile],s));
#endif
            CHECK(cudaStreamSynchronize(s));
        } else {
            for (int pass=0;pass<8;pass++) for(int j=0;j<arms;j++) {
                int arm=(pass%2 ? arms-1-j : j);
#if defined(Q4_SIX_TUNE) || defined(Q4_PLANAR)
                format(arm!=0);
#endif
                CHECK(cudaEventRecord(start,s));
                for (int rep=0;rep<3;rep++) CHECK(cudaGraphLaunch(exec[arm],s));
                CHECK(cudaEventRecord(stop,s));
                CHECK(cudaEventSynchronize(stop));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,start,stop));
                printf("tiles offset=%d b=%d type=%d layers=%d pass=%d arm=%d us=%.4f\n",
                       offset,b,type,count,pass,arm,1000*ms/(3*count));
            }
        }
#if defined(Q4_SIX_TUNE) || defined(Q4_PLANAR)
        format(false);
#endif
        fflush(stdout);
        for (auto v:exec) if(v) CHECK(cudaGraphExecDestroy(v));
    }
#ifndef Q4_STRIPED_GATE
    if (profile>=0) CHECK(cudaProfilerStop());
#endif
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaStreamDestroy(s));
}
#define Q4_TILE_BENCH
#include "block.cu"
