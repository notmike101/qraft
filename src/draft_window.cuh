#pragma once
// Proposal attention only. Every group of eight adjacent queries uses the
// same history start and KV head. Accumulate in FP32 and retain the full
// sliding window, including all eight candidate positions.
__device__ __forceinline__ unsigned tensorInput(float x) {
    unsigned v;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(v) : "f"(x));
    return v;
}
__device__ __forceinline__ void windowProduct(float4 &s,float a,float b,float c,float d,float x,float y) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(s.x),"+f"(s.y),"+f"(s.z),"+f"(s.w)
                 : "r"(tensorInput(a)),"r"(tensorInput(b)),"r"(tensorInput(c)),"r"(tensorInput(d)),
                   "r"(tensorInput(x)),"r"(tensorInput(y)));
}

template<int W,int U>
__global__ void windowDots(C q,C k,C history,F raw,const int2 *args) {
    int group=blockIdx.y, t=group/2, head=(group%2)*128;
    int lane=threadIdx.x%32, r=lane/4, l=lane%4;
    int base=(blockIdx.x*W+threadIdx.x/32)*16;
    if(base>=2056) return;
    int n=2047-t;
    auto key=[&](int i) {
        int p=min(i,n+7);
        return (p<n?history+(args->y+t+1+p)*256:k+(p-n)*256)+head+l;
    };
    C a=key(base+r),b=key(base+r+8);
    C x=q+(group*8+r)*128+l;
    float4 z={};
#pragma unroll U
    for(int i=0;i<128;i+=8)
        windowProduct(z,a[i],b[i],a[i+4],b[i+4],x[i],x[i+4]);
    int row=base+r;
    F p=raw+(group*8+2*l)*2056;
    if(row<n+8) {
        p[row]=z.x*.0883883476483f;
        p[2056+row]=z.y*.0883883476483f;
    }
    if(row+8<n+8) {
        p[row+8]=z.z*.0883883476483f;
        p[2056+row+8]=z.w*.0883883476483f;
    }
}

// Split position tiles across warps. The first 2040 entries are present in
// every history. Predicate only the last two eight-entry tiles.
template<int W,int Unroll,int Parts>
__global__ void windowValues(C scores,C v,C history,F out,const int2 *args) {
    int group=blockIdx.y,t=group/2,head=(group%2)*128;
    int warp=threadIdx.x/32,lane=threadIdx.x%32,r=lane/4,l=lane%4;
    int col=blockIdx.x*16+r,n=2047-t;
    C base=history+(args->y+t+1)*256+head+col;
    C raw=scores+(8*group+r)*2056;
    float4 z={};
    int start=warp+blockIdx.z*W;
#pragma unroll Unroll
    for(int i=start;i<255;i+=W*Parts) {
        C a=base+(i*8+l)*256;
        windowProduct(z,a[0],a[8],a[1024],a[1032],raw[8*i+l],raw[8*i+l+4]);
    }
#pragma unroll
    for(int i=255;i<257;i++) {
        if(i%(W*Parts)!=start) continue;
        int p=i*8+l;
        auto val=[&](int index) {
            return index<n?base+index*256:v+min(index-n,7)*256+head+col;
        };
        C a=val(p),b=val(p+4);
        windowProduct(z,a[0],a[8],b[0],b[8],p<n+8?raw[p]:0.f,p+4<n+8?raw[p+4]:0.f);
    }
    __shared__ float4 partial[W*32];
    partial[threadIdx.x]=z;
    __syncthreads();
    if(warp) return;
#pragma unroll
    for(int i=1;i<W;i++) {
        auto h=partial[i*32+lane];
        z.x+=h.x;z.y+=h.y;z.z+=h.z;z.w+=h.w;
    }
    int row=group*8+2*l;
    F dst=out+blockIdx.z*16384+row*128+col;
    float inv0=Parts==1?scores[row*2056+2055]:1.f;
    float inv1=Parts==1?scores[(row+1)*2056+2055]:1.f;
    dst[0]=z.x*inv0;dst[128]=z.y*inv1;
    dst[8]=z.z*inv0;dst[136]=z.w*inv1;
}

template<int Parts>
__global__ void combineValues(C partial,C scores,F out) {
    int j=blockIdx.x*128+threadIdx.x;
    float z=partial[j];
#pragma unroll
    for(int i=1;i<Parts;i++) z+=partial[i*16384+j];
    out[j]=z*scores[blockIdx.x*2056+2055];
}
template<int W,int U,int Parts>
inline void runWindowValues(cudaStream_t stream,F raw,C v,C past,F scratch,F out,const int2 *args) {
    normalizeWindow<<<128,256,0,stream>>>(raw,args);
    windowValues<W,U,Parts><<<dim3(8,16,Parts),32*W,0,stream>>>(raw,v,past,Parts==1?out:scratch,args);
    if constexpr(Parts>1) combineValues<Parts><<<128,128,0,stream>>>(scratch,raw,out);
}
