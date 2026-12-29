#pragma once

// Arm 0 is the full verifier path. Arms 1-3 replay sparse selections only.
namespace value_quads {
template<int Arm, bool DenseOnly = false>
__device__ __forceinline__ void quadBody(const Input *in, C q, Cache c, const int *ids, F partial) {
    constexpr int chunks = 33;
    int t = blockIdx.z, h = blockIdx.y*4;
    if (blockIdx.x==8) {
        attentionGroup<4,false,16,1>(in,q,c,ids,partial,chunks,h,t,32u);
        return;
    }
    if constexpr (Arm==0) {
        // One query position per block. Keep all threads on the same
        // barriers, including the case of a partially populated split.
        if (in[t].pos<2051) {
#pragma unroll 1
            for (unsigned k=0;k<4;++k) {
                // Once the device position is known to be dense, the
                // full sparse shortcut inside attentionGroup is unreachable.
                attentionGroup<4,false,16,DenseOnly ? 0 : 1>(in,q,c,ids,partial,chunks,h,t,4*blockIdx.x+k);
                __syncthreads();
            }
            return;
        }
    }
    constexpr bool contiguous = Arm==0 || Arm==2;
    // Four independent teams of two warps. Each warp scores 32 keys
    // for all four heads and normalizes two heads after the barrier.
    int team = threadIdx.x/64, i = threadIdx.x%64, lane = i%32, warp = i/32;
    int split = 4*blockIdx.x+team;
    const int *list = ids + t*512 + split*16;
    const half *kv = c.kv + (h/8)*256;
    C query = q + t*8192 + h*512;
    F out = partial + ((t*16+h)*chunks+split)*258;
    __shared__ float scores[4][4][68];
    auto &p = scores[team];
#pragma unroll
    for (int step=0;step<4;++step) {
        float dots[32] = {};
#pragma unroll
        for (int r=0;r<8;++r) {
            float a[4];
#pragma unroll
            for (int z=0;z<4;++z)
                a[z] = query[z*512+32*r+lane];
#pragma unroll
            for (int j=0;j<8;++j) {
                int row = list[8*warp+2*step+j/4];
                float k = __half2float(kv[row*4096+(j%4)*1024+32*r+lane]);
#pragma unroll
                for (int z=0;z<4;++z)
                    dots[8*z+j] += a[z]*k;
            }
        }
        p[lane/8][warp*32+step*8+lane%8] = reduceScatter<16>(dots,lane)*.0625f;
    }
    __syncthreads();
#pragma unroll
    for (int h0=0;h0<2;++h0) {
        int head = 2*warp+h0;
        float a = p[head][lane], b = p[head][32+lane];
        float peak = fmaxf(a,b);
#pragma unroll
        for (int d=16;d;d>>=1)
            peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
        float pa = expf(a-peak), pb = expf(b-peak);
        p[head][lane] = pa;
        p[head][32+lane] = pb;
        float sum = warpSum(pa)+warpSum(pb);
        if (!lane) {
            out[head*chunks*258+256] = peak;
            out[head*chunks*258+257] = sum;
        }
    }
    __syncthreads();
    // Adjacent components permit one aligned 64-bit read. The second
    // layout uses two 32-bit reads but keeps both output stores contiguous.
    struct alignas(8) Pairs { half2 a,b; };
    float2 v[4][2] = {};
    constexpr int valueUnroll = Arm==3 ? 4 : 16;
#pragma unroll valueUnroll
    for (int g=0;g<16;++g) {
        const half *base = kv + list[g]*4096 + 512;
#pragma unroll
        for (int j=0;j<4;++j) {
            const half *row = base + j*1024;
            float2 x[2];
            if constexpr (contiguous) {
                auto pairs = reinterpret_cast<const half2 *>(row);
                x[0] = __half22float2(pairs[i]);
                x[1] = __half22float2(pairs[i+64]);
            } else {
                Pairs block = reinterpret_cast<const Pairs *>(row)[i];
                x[0] = __half22float2(block.a);
                x[1] = __half22float2(block.b);
            }
#pragma unroll
            for (int z=0;z<4;++z) {
                float prob = p[z][4*g+j];
#pragma unroll
                for (int w=0;w<2;++w) {
                    v[z][w].x += prob*x[w].x;
                    v[z][w].y += prob*x[w].y;
                }
            }
        }
    }
    // The 258-float pitch guarantees only float2 alignment.
#pragma unroll
    for (int z=0;z<4;++z) {
        auto dst = reinterpret_cast<float2 *>(out+z*chunks*258);
        dst[contiguous ? i : 2*i] = v[z][0];
        dst[contiguous ? i+64 : 2*i+1] = v[z][1];
    }
}

template<int Arm>
__global__ void quadValues(const Input *in, C q, Cache c, const int *ids, F partial) {
    quadBody<Arm>(in,q,c,ids,partial);
}

__global__ void __launch_bounds__(256,2)
boundedValues(const Input *in, C q, Cache c, const int *ids, F partial) {
    quadBody<0>(in,q,c,ids,partial);
}

template<int Arm>
void launch(const Input *in, C q, Cache c, const int *ids, F out, int batch, cudaStream_t stream=nullptr) {
    quadValues<Arm><<<dim3(9,4,batch),256,0,stream>>>(in,q,c,ids,out);
}
}
