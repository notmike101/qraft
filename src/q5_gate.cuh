#pragma once

#ifdef QRAFT_DYNAMIC5S
constexpr int rawGateType = IQ4XS, rawGateStride = 1088;
#else
constexpr int rawGateType = Q6K, rawGateStride = 1680;
#endif
constexpr int rawGateBytes = rawGateStride * 512;

// Q5_K_S instead keeps raw IQ4_XS in layers 0..7.
// Q5_K_XL keeps raw Q6_K gate and up blocks in layers 32..39.
// Reuse the grouped XOR reduction and four-component activation layout.
// The short list can reuse panel storage once all long tiles finish.
template<int Width, class G>
__global__ void __launch_bounds__(128, 2)
rawSixTile(const G *g, B gate, B up, C panel, F y) {
    routedProduct<rawGateType,8,false,Width,true,false,128,1,false,true,true>(
        g,gate,panel,y,blockIdx.x,up);
}

template<class G>
inline void rawSixWindow(cudaStream_t stream, const G *g, B gate, B up, C x, F panel, F y) {
    rawSixTile<8><<<dim3(32,G::longRows/2),128,0,stream>>>(g,gate,up,panel,y);
    stageGateRows<false,true>(stream,g,x,panel);
    rawSixTile<4><<<dim3(32,256),128,0,stream>>>(g,gate,up,panel,y);
}

#ifdef QRAFT_DYNAMIC5S
// The first two layers also expand tokens and PLE. Their 256-row groups
// use separate gate and up products with a common staged panel.
inline void iqXsPanel(cudaStream_t s, const Groups *g, B w, C panel, F y) {
    routedTile<IQ4XS,8,2,false,8,true><<<dim3(16,Groups::longRows/2),128,0,s>>>(g,w,panel,y);
    routedTile<IQ4XS,8,2,false,4,true><<<dim3(16,256),128,0,s>>>(g,w,panel,y);
}
#endif

// Route IDs have already been translated to slots. The two gate planes
// are ready on the main stream while the signed down plane can still fill.
__global__ void rawSixVerify(Bank bank, B g, B u, C x, F out, const int *slots) {
    int t = blockIdx.y / 9, expert = blockIdx.y % 9;
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    x += t * 2048;
    float a,b;
    if (expert == 8) {
        a = packedDot<2048,512>(g,x,row);
        b = packedDot<2048,512>(u,x,row);
    } else {
        B w = bank.base + size_t(slots[t*8+expert])*bank.gate + row*rawGateStride;
        a = dot<rawGateType>(w,x,2048);
        b = dot<rawGateType>(w + bank.offset(1,bank.slots),x,2048);
    }
    if (!(threadIdx.x & 31))
        out[t*9216 + expert*512 + row] = silu(a)*b;
}
