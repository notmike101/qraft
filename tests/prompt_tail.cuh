#pragma once

// Compare ways of assigning the 65 four-output groups to four-warp blocks.
// All cases use the same packed weights and accumulators as the v78 control.
namespace prompt_tail {
template<int Layout>
__global__ void __launch_bounds__(128,5)
inject(B w, const float4 *__restrict__ x, F y, int tiles) {
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int group, tile;
    if constexpr (Layout == 1) {
        // Preserve block order for the first 256 outputs. A final block
        // computes up to four eight-position tiles of the injection.
        int idx = blockIdx.x;
        group = 4*(idx/tiles) + warp;
        tile = idx%tiles;
        if (idx>=16*tiles) {
            group = 64;
            tile = 4*(idx-16*tiles) + warp;
        }
    } else if constexpr (Layout == 2) {
        // One warp per tile within a group, including the main outputs.
        int i = 4*blockIdx.x + warp;
        group = i/tiles;
        tile = i%tiles;
    } else {
        // Consecutive output groups share a tile, crossing from group
        // 64 to group 0 of the next tile inside the block as needed.
        int i = 4*blockIdx.x + warp;
        group = i%65;
        tile = i/65;
    }
    if (tile>=tiles || group>=65)
        return;
    int row = group*4, first = tile*8;
    float acc[8][4] = {};
    zipProducts<8192,4,4,8,2,false,false>(w,x,260,lane,row,first,acc);
    float vals[32];
#pragma unroll
    for (int j=0; j<32; ++j)
        vals[j] = acc[j/4][j%4];
    y[(first+lane/4)*260+row+lane%4] = reduceScatter<16>(vals,lane);
}

inline void run(int arm, B w, C x, F y, F temp, int b) {
    if (arm==0)
        return zipProjection<8192,4,4,8,2,5,1>(nullptr,w,x,y,temp,260,b);
    auto panel = reinterpret_cast<float4 *>(temp);
    zipPositions<4,8192,8192><<<dim3(32,b/4),256>>>(x,panel);
    int tiles = b/8, blocks = (tiles*65+3)/4;
    switch (arm) {
        case 1: return inject<1><<<blocks,128>>>(w,panel,y,tiles);
        case 2: return inject<2><<<blocks,128>>>(w,panel,y,tiles);
        case 3: return inject<3><<<blocks,128>>>(w,panel,y,tiles);
    }
    require(false,"unknown injection layout");
}
}
