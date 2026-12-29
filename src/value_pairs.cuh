#pragma once

// Arm zero includes the dense prefix. The three replay variants assume
// 512 selected blocks and are instantiated only by the sparse probe.
namespace value_pairs {
template<int Arm>
__global__ void pairedValues(const Input *in, C q, Cache c, const int *ids, F partial) {
    constexpr int chunks = 33;
    int t = blockIdx.z, h = blockIdx.y*4;
    if (blockIdx.x==16) {
        attentionGroup<4,false,16,1>(in,q,c,ids,partial,chunks,h,t,32u);
        return;
    }
    if constexpr (Arm==0) {
        // Position is device data during graph replay. All threads in the
        // block share this query, even across the dense-to-sparse transition.
        if (in[t].pos<2051) {
            unsigned first = 2*blockIdx.x;
            attentionGroup<4,false,16,1>(in,q,c,ids,partial,chunks,h,t,first);
            __syncthreads();
            attentionGroup<4,false,16,1>(in,q,c,ids,partial,chunks,h,t,first+1);
            return;
        }
    }
    // Two independent 128-thread teams per block. Both teams take the
    // same barriers. Each warp computes eight keys twice for four heads.
    int team = threadIdx.x/128, i = threadIdx.x%128, lane = i%32, warp = i/32;
    int split = 2*blockIdx.x+team;
    const int *list = ids + t*512 + split*16;
    const half *kv = c.kv + (h/8)*256;
    C query = q + t*8192 + h*512;
    F out = partial + ((t*16+h)*chunks+split)*258;
    __shared__ float scores[2][4][68];
    auto &p = scores[team];
    constexpr int groups = Arm==2 ? 2 : 1;
#pragma unroll
    for (int step=0;step<2;step+=groups) {
        float dots[groups][32] = {};
#pragma unroll
        for (int r=0;r<8;++r) {
            float a[4];
#pragma unroll
            for (int z=0;z<4;++z)
                a[z] = query[z*512+32*r+lane];
#pragma unroll
            for (int g=0;g<groups;++g) {
#pragma unroll
                for (int j=0;j<8;++j) {
                    int row = list[4*warp+2*(step+g)+j/4];
                    float k = __half2float(kv[row*4096+(j%4)*1024+32*r+lane]);
#pragma unroll
                    for (int z=0;z<4;++z)
                        dots[g][8*z+j] += a[z]*k;
                }
            }
        }
#pragma unroll
        for (int g=0;g<groups;++g)
            p[lane/8][warp*16+(step+g)*8+lane%8] = reduceScatter<16>(dots[g],lane)*.0625f;
    }
    __syncthreads();
    // A warp owns both halves of one head. Keep the original sum of
    // two XOR reductions, with all 64 values in their original positions.
    float a = p[warp][lane], b = p[warp][32+lane];
    float peak = fmaxf(a,b);
#pragma unroll
    for (int d=16;d;d>>=1)
        peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    float pa = expf(a-peak), pb = expf(b-peak);
    p[warp][lane] = pa;
    p[warp][32+lane] = pb;
    float sum = warpSum(pa)+warpSum(pb);
    if (!lane) {
        out[warp*chunks*258+256] = peak;
        out[warp*chunks*258+257] = sum;
    }
    __syncthreads();
    // Read adjacent value components together. They use the same four
    // probabilities but independent FP32 accumulators in position order.
    float2 v[4] = {};
    constexpr int valueUnroll = Arm==3 ? 4 : 16;
#pragma unroll valueUnroll
    for (int g=0;g<16;++g) {
        const half *base = kv + list[g]*4096 + 512 + 2*i;
#pragma unroll
        for (int j=0;j<4;++j) {
            float2 x = __half22float2(*reinterpret_cast<const half2 *>(base+j*1024));
#pragma unroll
            for (int z=0;z<4;++z) {
                float prob = p[z][4*g+j];
                v[z].x += prob*x.x;
                v[z].y += prob*x.y;
            }
        }
    }
#pragma unroll
    for (int z=0;z<4;++z)
        reinterpret_cast<float2 *>(out+z*chunks*258)[i] = v[z];
}

template<int Arm>
void launch(const Input *in, C q, Cache c, const int *ids, F out, int batch, cudaStream_t stream=nullptr) {
    pairedValues<Arm><<<dim3(17,4,batch),256,0,stream>>>(in,q,c,ids,out);
}
}
