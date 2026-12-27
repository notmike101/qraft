#pragma once
// Increase the number of positions reusing each decoded Q8 weight.
// Compare 64, 96 and 128 accumulators per lane with equal input packing.
// Complete a possible 16-position remainder with the production kernel.
namespace prompt_span {
constexpr int arms = 10;
template<int N, int R, int T, int Unroll, int Blocks, int Threads = 128>
void launch(B w, const float4 *x, F y, int m, int batch) {
    static_assert((256%T==0 || 256%T==16) && (240%T==0 || 240%T==16));
    constexpr int rows = (Threads/32)*R*4;
    dim3 grid(4,batch/T,m/rows);
    zippedPrompt<N,4,R,T,Unroll,Blocks,false,Threads><<<grid,Threads>>>(w,x,y,m);
    int complete = batch/T*T;
    if (batch!=complete)
        zippedPrompt<N,4,4,16,4,3,false><<<dim3(4,1,m/64),128>>>(
            w,x+complete/4*N,y+complete*m,m);
}

template<int N>
void run(int arm, B w, C input, F y, F temp, int m, int batch) {
    require((batch==256 || batch==240) && m%64==0,"position span shape");
    if (!arm) return zipProjection<N,4,4,16,4,3,4>(nullptr,w,input,y,temp,m,batch);
    auto *x = reinterpret_cast<float4 *>(temp);
    zipPositions<4,N><<<dim3(N/256,batch/4),256>>>(input,x);
    switch (arm) {
#define SPAN(ID,...) case ID: return launch<N,__VA_ARGS__>(w,x,y,m,batch)
        SPAN(1,2,32,1,3);
        SPAN(2,2,32,2,3);
        SPAN(3,2,32,2,4);
        SPAN(4,4,24,1,3);
        SPAN(5,4,24,2,3);
        SPAN(6,4,24,2,2);
        SPAN(7,4,32,1,2);
        SPAN(8,4,32,2,2);
        SPAN(9,2,48,1,3);
#undef SPAN
    }
}
}
