#pragma once
// Included inside proposal. Each warp computes 16 outputs by 8 draft columns.
// Weight fragments are arranged once on device, without requantization.
__global__ void packDraftTiles(const bf *src, uint4 *packed, int cols) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int lane=i&31;
    int base=(i/(2*cols))*16*cols+((i>>5)%(cols/16))*16;
    int pos=base+(lane>>2)*cols+(lane&3)*2;
    auto p=reinterpret_cast<const unsigned *>(src+pos);
    packed[i]=make_uint4(p[0],p[4*cols],p[4],p[4*cols+4]);
}

// Select one of the eight activation columns per group of four lanes.
// Pad column 7 for the seven-position language head.
template<int W,int Unroll,int B>
__global__ void draftTile(const uint4 *__restrict__ a, const bf *__restrict__ activations,
                          float *__restrict__ out, int rows, int cols) {
    int t=threadIdx.x, lane=t&31;
    int column=lane>>2;
    int start=blockIdx.x*2*cols;
    auto x=reinterpret_cast<const unsigned *>(activations+(column%B)*cols);
    float d0=0,d1=0,d2=0,d3=0;
#pragma unroll Unroll
    for(int j=t;j<2*cols;j+=32*W) {
        uint4 r=a[start+j];
        int k=(j/32)*8+(lane&3);
        unsigned b0=x[k],b1=x[k+4];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
                     : "r"(r.x),"r"(r.y),"r"(r.z),"r"(r.w),"r"(b0),"r"(b1));
    }
    if constexpr(W>1) {
        __shared__ float4 sums[W*32];
        sums[t]=make_float4(d0,d1,d2,d3);
        __syncthreads();
        if(t>=32) return;
#pragma unroll
        for(int w=1;w<W;w++) {
            auto v=sums[w*32+lane];
            d0+=v.x; d1+=v.y; d2+=v.z; d3+=v.w;
        }
    }
    int i=blockIdx.x*16+column+(lane&3)*2*rows;
    out[i]=d0; out[i+8]=d2;
    if(B==8 || (lane&3)<3) {
        out[i+rows]=d1; out[i+rows+8]=d3;
    }
}
