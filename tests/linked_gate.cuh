#pragma once
// Join consecutive quads only within a single expert. The down projection
// still consumes the original pair list and untouched activation addresses.
namespace linked_gate {
using namespace eight_window;
constexpr int capacity = Pairs::maxPair/4;
struct Runs {
    int joined, left, first[capacity], last[256];
};

__global__ void schedule(const G *g, Schedule *s, Runs *runs) {
    quad_routes::buildGroups(g,s);
    __syncwarp();
    int lane = threadIdx.x, joined = 0, left = 0;
    unsigned lower = (1u<<lane)-1;
    for (int base=0; base<s->quads; base+=32) {
        int j = base+lane, idx = -1;
        bool pair = false, one = false;
        if (j<s->quads) {
            idx = s->base.pair[2*j];
            Tile t = g->list[idx];
            if (t.offset%64==0) {
                pair = g->count[t.expert]-t.offset>=61;
                one = !pair;
            }
        }
        unsigned a = __ballot_sync(0xffffffff,pair);
        unsigned b = __ballot_sync(0xffffffff,one);
        if (pair) runs->first[joined+__popc(a&lower)] = idx;
        if (one) runs->last[left+__popc(b&lower)] = idx;
        joined += __popc(a);
        left += __popc(b);
    }
    if (!lane) {
        runs->joined = joined;
        runs->left = left;
    }
}

template<int T>
__global__ void __launch_bounds__(128,2)
residual(const G *g, const Runs *runs, B gate, B up, C x, F y) {
    if (blockIdx.y>=runs->left) return;
    routedProduct<T,4,T==Q5K,32,true,true,128,1,false,true,true,true>(
        g,gate,x,y,blockIdx.x,up,nullptr,runs->last[blockIdx.y]);
}

// Match the original affine reconstruction, including the two different
// minimum conversions. The Q5 high byte stores the final eight code bits.
template<int T> struct Block {
    unsigned sc[2], mn[2], q, high;
    float d, dm;
    __device__ __forceinline__ void load(B base, int row, int k, int lane) {
        B p = base+(row*8+k)*(T==Q4K ? 144 : 176);
        uint4 h = *reinterpret_cast<const uint4 *>(p);
        d = __half2float(__ushort_as_half(h.x&65535));
        dm = __half2float(__ushort_as_half(h.x>>16));
        sc[0] = h.y&0x3f3f3f3fu;
        mn[0] = h.z&0x3f3f3f3fu;
        sc[1] = (h.w&0x0f0f0f0fu)|((h.y>>2)&0x30303030u);
        mn[1] = ((h.w>>4)&0x0f0f0f0fu)|((h.z>>2)&0x30303030u);
        q = reinterpret_cast<const unsigned *>(p+(T==Q4K ? 16 : 48))[lane];
        high = T==Q4K ? 0 : p[16+lane];
    }
    __device__ __forceinline__ float value(int j) const {
        unsigned code;
        if constexpr (T==Q4K) code = (q>>(4*j))&15;
        else code = j<6 ? (q>>(5*j))&31 : j==6 ? (q>>30)|((high&7)<<2) : high>>3;
        unsigned scale = __byte_perm(sc[j/4],0u,0x4440u+j%4);
        float v = __uint_as_float(0x4b000000u+scale*code)-8388608.f;
        float m;
        if constexpr (T==Q5K)
            m = __uint_as_float(__byte_perm(mn[j/4],0x4b000000u,0x7650u+j%4))-8388608.f;
        else m = float(__byte_perm(mn[j/4],0u,0x4440u+j%4));
        return d*v-dm*m;
    }
};

// A direct warp owns one output channel for all 64 assignments. In the
// exchange arm two warps compute two channels, each taking 32 assignments.
// Both accumulate exactly 128 floats per thread and decode two weight rows.
#ifdef PIPE_GATE
template<int T, bool Forward>
__global__ void __launch_bounds__(128,2)
pipelined(const G *g, const Runs *runs, B gate, B up, const float4 *x, F y) {
    constexpr bool Exchange = true;
#else
template<int T, bool Exchange>
__global__ void __launch_bounds__(128,2)
linked(const G *g, const Runs *runs, B gate, B up, const float4 *x, F y) {
#endif
    if (blockIdx.y>=runs->joined) return;
    int tile = runs->first[blockIdx.y], lane = threadIdx.x%32, warp = threadIdx.x/32;
    int row = blockIdx.x*4+warp;
    int channel = g->list[tile].expert*512+row;
    constexpr int width = Exchange ? 32 : 64;
    constexpr int outputs = Exchange ? 2 : 1;
    int first = 2*tile + (Exchange ? (warp%2)*8 : 0);
    __shared__ float2 shared[Exchange ? 2 : 1][Exchange ? 4 : 1][8][32];
    float a[outputs][width] = {}, b[outputs][width] = {};
#ifdef PIPE_GATE
    // Feed the first one or two activation groups independently of the
    // producer. In forward mode the next header can also cross the barrier.
    constexpr int lead = Forward ? 1 : 2;
    if constexpr (Forward) {
        Block<T> ga, upRow;
        ga.load(gate,channel,0,lane);
        upRow.load(up,channel,0,lane);
#pragma unroll
        for (int j=0; j<8; ++j)
            shared[0][warp][j][lane] = make_float2(ga.value(j),upRow.value(j));
    }
#endif
#pragma unroll 1
    for (int k=0; k<8; ++k) {
        Block<T> ga, upRow;
#ifdef PIPE_GATE
        float4 early[lead][8];
#pragma unroll
        for (int j=0; j<lead; ++j)
#pragma unroll
            for (int i=0; i<8; ++i)
                early[j][i] = x[(first+i)*2048+k*256+j*32+lane];
        int next = k+int(Forward);
        if (next<8) {
            ga.load(gate,channel,next,lane);
            upRow.load(up,channel,next,lane);
        }
        // Before writing bank k+1, all readers of k-1 have finished.
        // The last iteration only consumes bank 7.
        if constexpr (Forward) __syncthreads();
        if (next<8) {
#pragma unroll
            for (int j=0; j<8; ++j)
                shared[next%2][warp][j][lane] = make_float2(ga.value(j),upRow.value(j));
        }
        if constexpr (!Forward) __syncthreads();
#else
        ga.load(gate,channel,k,lane);
        upRow.load(up,channel,k,lane);
        if constexpr (Exchange) {
#pragma unroll
            for (int j=0; j<8; ++j)
                shared[k%2][warp][j][lane] = make_float2(ga.value(j),upRow.value(j));
            // The previous barrier retired every reader of this bank.
            __syncthreads();
        }
#endif
#pragma unroll
        for (int j=0; j<8; ++j) {
            float2 w[outputs];
            if constexpr (Exchange) {
                w[0] = shared[k%2][warp&~1][j][lane];
                w[1] = shared[k%2][warp|1][j][lane];
            } else {
                w[0] = make_float2(ga.value(j),upRow.value(j));
            }
#pragma unroll
            for (int i=0; i<width/4; ++i) {
#ifdef PIPE_GATE
                float4 v = j<lead ? early[j][i] : x[(first+i)*2048+k*256+j*32+lane];
#else
                float4 v = x[(first+i)*2048+k*256+j*32+lane];
#endif
#pragma unroll
                for (int r=0; r<outputs; ++r) {
                    a[r][4*i]   += v.x*w[r].x;
                    a[r][4*i+1] += v.y*w[r].x;
                    a[r][4*i+2] += v.z*w[r].x;
                    a[r][4*i+3] += v.w*w[r].x;
                    b[r][4*i]   += v.x*w[r].y;
                    b[r][4*i+1] += v.y*w[r].y;
                    b[r][4*i+2] += v.z*w[r].y;
                    b[r][4*i+3] += v.w*w[r].y;
                }
            }
        }
    }
#pragma unroll
    for (int r=0; r<outputs; ++r) {
#pragma unroll
        for (int half=0; half<width/32; ++half) {
            float left[32], right[32];
#pragma unroll
            for (int j=0; j<32; ++j) {
                left[j] = a[r][32*half+j];
                right[j] = b[r][32*half+j];
            }
            float lo = reduceScatter<16>(left,lane);
            float hi = reduceScatter<16>(right,lane);
            int col = Exchange ? (row&~1)+r : row;
            y[((first+8*half+lane/4)*512+col)*4+lane%4] = silu(lo)*hi;
        }
    }
}

template<int T>
void mainGrid(int mode, const G *g, const Runs *runs, B w, B up, F panel, F y) {
    dim3 grid(128,capacity);
    auto packed = reinterpret_cast<const float4 *>(panel);
#ifdef PIPE_GATE
    if (mode==1) pipelined<T,false><<<grid,128>>>(g,runs,w,up,packed,y);
    else pipelined<T,true><<<grid,128>>>(g,runs,w,up,packed,y);
#else
    if (mode==1) linked<T,false><<<grid,128>>>(g,runs,w,up,packed,y);
    else linked<T,true><<<grid,128>>>(g,runs,w,up,packed,y);
#endif
    residual<T><<<dim3(64,256),128>>>(g,runs,w,up,panel,y);
}

template<int T>
void remainder(const G *g, const Schedule *s, B w, B up, C x, F panel, F y) {
    eight_window::gateGrid<T,16,3,T==Q4K?2:1><<<dim3(64,256),128>>>(g,s,w,up,panel,y);
    constexpr int rows = T==Q4K ? 8 : 4;
    fusion_window::panelProjection<T,rows,8,T==Q4K?2:4,false,1,true,true>
        <<<dim3(256/rows,256),128>>>(g,&s->base,w,up,panel,y);
    stageGateRows<false,true>(nullptr,g,x,panel);
    fusion_window::panelProjection<T,8,4,4,false,1,true,false>
        <<<dim3(32,256),128>>>(g,&s->base,w,up,panel,y);
}
}
