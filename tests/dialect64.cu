// Device-code comparison only. Emit the production template specializations
// without linking or starting an inference process.
#include "../src/route_pair.cuh"
#include "../src/zipped_prompt.cuh"

void emit(B w, C x, F y, float4 *panel, const Groups *groups) {
    zipPositions<4,2048><<<dim3(8,64),256>>>(x,panel);
    zippedPrompt<2048,4,4,16,4,3,false><<<dim3(4,16,192),128>>>(w,panel,y,12288);
    zippedPrompt<4096,4,4,16,4,3,false><<<dim3(4,16,32),128>>>(w,panel,y,2048);
    zippedPrompt<8192,4,4,8,2,5,false><<<dim3(1,32,17),128>>>(w,panel,y,260);
    routedTile<Q4K,4,3,false,16,true,true,128,2><<<dim3(32,352),128>>>(groups,w,x,y);
    routedTile<Q5K,4,3,true,16,true,true><<<dim3(32,352),128>>>(groups,w,x,y);
}
