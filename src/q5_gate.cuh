#pragma once

// Q5_K_XL keeps raw Q6_K gate and up blocks in layers 32..39.
// Reuse the grouped XOR reduction and four-component activation layout.
// The short list can reuse panel storage once all long tiles finish.
template<int Width, class G>
__global__ void __launch_bounds__(128, 2)
rawSixTile(const G *g, B gate, B up, C panel, F y) {
    routedProduct<Q6K,8,false,Width,true,false,128,1,false,true,true>(
        g,gate,panel,y,blockIdx.x,up);
}

template<class G>
inline void rawSixWindow(cudaStream_t stream, const G *g, B gate, B up, C x, F panel, F y) {
    rawSixTile<8><<<dim3(32,G::longRows/2),128,0,stream>>>(g,gate,up,panel,y);
    stageGateRows<false,true>(stream,g,x,panel);
    rawSixTile<4><<<dim3(32,256),128,0,stream>>>(g,gate,up,panel,y);
}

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
        B w = bank.base + size_t(slots[t*8+expert])*bank.gate + row*1680;
        a = dot<Q6K>(w,x,2048);
        b = dot<Q6K>(w + bank.offset(1,bank.slots),x,2048);
    }
    if (!(threadIdx.x & 31))
        out[t*9216 + expert*512 + row] = silu(a)*b;
}
