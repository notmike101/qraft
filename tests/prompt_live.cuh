#pragma once

// Limit the lifetime of activation vectors and converted codes without
// changing the 16 positions by four outputs assigned to each warp.
namespace prompt_live {
constexpr int arms = 11;

template<int N, int Vectors, int Rows, int Unroll, int Blocks>
__global__ void __launch_bounds__(128,Blocks)
product(B w, const float4 *__restrict__ x, F y, int m) {
    static_assert(4%Vectors==0 && 4%Rows==0);
    int lane = threadIdx.x%32;
    int row = (blockIdx.z*gridDim.x + blockIdx.x)*16 + threadIdx.x/32*4;
    int first = blockIdx.y*16;
    auto codes = reinterpret_cast<const unsigned *>(w) + row*(N/4) + lane;
    auto scales = reinterpret_cast<const uint2 *>(w + N*m) + row*(N/128);
    float acc[16][4] = {};
#pragma unroll Unroll
    for (int k=0; k<N/128; ++k) {
        unsigned q[4];
        uint2 d[4];
#pragma unroll
        for (int r=0; r<4; ++r) {
            q[r] = codes[r*(N/4) + k*32];
            d[r] = scales[r*(N/128) + k];
        }
#pragma unroll
        for (int f=0; f<4; ++f) {
#pragma unroll
            for (int p0=0; p0<4; p0+=Vectors) {
                float4 v[Vectors];
#pragma unroll
                for (int p=0; p<Vectors; ++p)
                    v[p] = x[(first/4 + p0+p)*N + k*128 + f*32 + lane];
#pragma unroll
                for (int r0=0; r0<4; r0+=Rows) {
                    float scale[Rows], code[Rows];
#pragma unroll
                    for (int i=0; i<Rows; ++i) {
                        int r = r0+i;
                        unsigned bits = (f<2 ? d[r].x : d[r].y) >> (16*(f%2));
                        scale[i] = __half2float(__ushort_as_half(bits & 65535));
                        code[i] = float((signed char)(q[r] >> (8*f)));
                    }
#pragma unroll
                    for (int p=0; p<Vectors; ++p) {
                        int a = 4*(p0+p);
#pragma unroll
                        for (int i=0; i<Rows; ++i) {
                            acc[a+0][r0+i] += v[p].x * scale[i] * code[i];
                            acc[a+1][r0+i] += v[p].y * scale[i] * code[i];
                            acc[a+2][r0+i] += v[p].z * scale[i] * code[i];
                            acc[a+3][r0+i] += v[p].w * scale[i] * code[i];
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int offset=0; offset<64; offset+=32) {
        float vals[32];
#pragma unroll
        for (int j=0; j<32; ++j)
            vals[j] = acc[(offset+j)/4][j%4];
        y[(first+(offset+lane)/4)*m + row + lane%4] = reduceScatter<16>(vals,lane);
    }
}

template<int N>
void run(int arm, B w, C x, F y, F temp, int m, int batch) {
    if (arm==0)
        return zipProjection<N,4,4,16,4,3,4>(nullptr,w,x,y,temp,m,batch);
    auto panel = reinterpret_cast<float4 *>(temp);
    zipPositions<4,N><<<dim3(N/256,batch/4),256>>>(x,panel);
    dim3 grid(4,batch/16,m/64);
    switch (arm) {
#define LIVE(I,V,R,U,B) case I: return product<N,V,R,U,B><<<grid,128>>>(w,panel,y,m)
        LIVE(1,1,1,4,3);
        LIVE(2,1,2,4,3);
        LIVE(3,1,4,4,3);
        LIVE(4,2,1,4,3);
        LIVE(5,2,2,4,3);
        LIVE(6,2,4,4,3);
        LIVE(7,4,2,4,3);
        LIVE(8,1,2,2,3);
        LIVE(9,1,2,2,4);
        LIVE(10,2,2,4,4);
#undef LIVE
    }
    require(false,"unknown product schedule");
}
}
