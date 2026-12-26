#pragma once
// Regroup four consecutive packed char4 tiles in lane order. The scales
// remain in the original dense plane and are passed separately.
__global__ void laneQ8(B src, Byte *dst, int tiles) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if (idx >= tiles*8) return;
    int off=(idx/32)*128+(idx&31);
    auto q=reinterpret_cast<const unsigned *>(src)+off;
    reinterpret_cast<uint4 *>(dst)[idx]=make_uint4(q[0],q[32],q[64],q[96]);
}
// Each block owns 1024 consecutive bytes. Finish all reads before
// overwriting those bytes. The per-row scale plane stays untouched.
__global__ void laneInPlace(Byte *src) {
    int l=threadIdx.x;
    auto q=reinterpret_cast<unsigned *>(src)+blockIdx.x*256;
    int first=(l/32)*128+(l&31);
    uint4 value=make_uint4(q[first],q[first+32],q[first+64],q[first+96]);
    __syncthreads();
    reinterpret_cast<uint4 *>(q)[l]=value;
}

template <int Mode,int Unroll,int Stripe=0,int Group=1>
__global__ void laneHC(B w,B vectors,const float4 *__restrict__ x,F low) {
    int group=blockIdx.x, token=blockIdx.y;
    if constexpr (Stripe) {
        int index=blockIdx.y*gridDim.x+blockIdx.x;
        group=index/(Stripe*gridDim.y)*Stripe+index%Stripe;
        token=index/Stripe%gridDim.y;
    }
    int warp=(group*blockDim.x+threadIdx.x)/32;
    int row=warp/Group, l=threadIdx.x&31;
    token=token*Group+warp%Group;
    if (row >= 260) return;
    auto sc=(const uint2 *)(w+260*8192)+row*64;
    [[maybe_unused]] uint4 scales;
    if constexpr (Mode&2) scales=((const uint4 *)sc)[l];
    float sum=0;
#pragma unroll Unroll
    for (int i=0;i<16;i++) {
        [[maybe_unused]] uint4 q;
        if constexpr (Mode&1) q=((const uint4 *)vectors)[row*512+i*32+l];
#pragma unroll
        for (int j=0;j<4;j++) {
            char4 z;
            if constexpr (Mode&1) {
                unsigned u=j==0?q.x:j==1?q.y:j==2?q.z:q.w;
                memcpy(&z,&u,4);
            } else z=((const char4 *)w)[row*2048+(4*i+j)*32+l];
            uint2 d;
            if constexpr (Mode&2) {
                int idx=i*2+j/2;
                d.x=__shfl_sync(~0u,(j&1)?scales.z:scales.x,idx);
                d.y=__shfl_sync(~0u,(j&1)?scales.w:scales.y,idx);
            } else if constexpr (Mode&4) {
                auto p=((const uint4 *)sc)[i*2+j/2];
                d=(j&1)?make_uint2(p.z,p.w):make_uint2(p.x,p.y);
            } else d=sc[4*i+j];
            auto a=x[token*2048+(4*i+j)*32+l];
            sum+=a.x*__half2float(__ushort_as_half(d.x & 65535))*z.x;
            sum+=a.y*__half2float(__ushort_as_half(d.x >> 16))*z.y;
            sum+=a.z*__half2float(__ushort_as_half(d.y & 65535))*z.z;
            sum+=a.w*__half2float(__ushort_as_half(d.y >> 16))*z.w;
        }
    }
    float v=warpSum(sum);
    if (!l) low[token*260+row]=row<256?silu(v*.25f):v;
}
