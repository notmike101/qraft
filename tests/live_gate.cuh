#pragma once

namespace live_gate {
using namespace quad_routes;

#ifdef JOINT_SCALE
template<int T>
__global__ void __launch_bounds__(128,2)
coefficients(const G *g, const Schedule *s, B w, B up, C x, F y) {
    int i = index<32>(s);
    if (i<0) return;
    routedProduct<T,4,T==Q5K,32,true,true,128,1,true,true,true,true>(
        g,w,x,y,blockIdx.x,up,nullptr,i);
}
#else
// Keep the same packed input, 128 accumulators and reduction tree. Pass a
// vector pointer to update all four channels before reading the next vector.
template<int T>
__global__ void __launch_bounds__(128,2)
immediate(const G *g, const Schedule *s, B w, B up, C x, F y) {
    int i = index<32>(s);
    if (i<0) return;
    routedProduct<T,4,T==Q5K,32,true,true,128,1,false,true,true,true>(
        g,w,reinterpret_cast<const float4 *>(x),y,blockIdx.x,up,nullptr,i);
}
#endif

template<int T>
void apply(int arm, const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    if (!arm) return quad_routes::apply<T>(nullptr,g,s,w,up,x,panel,y);
#ifdef JOINT_SCALE
    coefficients<T><<<dim3(64,maxQuad),128>>>(g,s,w,up,panel,y);
#else
    immediate<T><<<dim3(64,maxQuad),128>>>(g,s,w,up,panel,y);
#endif
    gateGrid<T,4,16,3,T==Q4K?2:1><<<dim3(64,256),128>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(nullptr,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128>>>(g,&s->base,w,up,panel,y);
}
}
