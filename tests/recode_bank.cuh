#pragma once
// Switch only referenced experts between the current layout and signed six.
// An expert repeated in this batch is visited just once, even across peers.
template<bool Signed>
__global__ void convertRows(Bank bank,const int *slots) {
    int slot=slots[blockIdx.y];
    for(int i=0;i<blockIdx.y;i++) if(slots[i]==slot) return;
    Byte *down=bank.base+bank.offset(2,bank.slots)+slot*bank.down;
    int block=blockIdx.x*8+threadIdx.x/32;
    Byte *tile=down+block/32*6720;
    int i=(block%32)*32+threadIdx.x%32;
    auto q=(unsigned *)tile;
    auto h=(unsigned short *)(tile+4096);
    unsigned a=q[i],b=h[i];
    if constexpr(Signed) {
        uint2 z=signedCodes(a,b);
        q[i]=z.x;h[i]=z.y;
    } else {
        unsigned x=0,y=0;
#pragma unroll
        for(int j=0;j<8;j++) {
            unsigned v=j<4?a:(a>>24)|(b<<8);
            unsigned c=((v>>(6*(j&3)))&63)^32u;
            x|=(c&15)<<(16*(j/4)+8*(j%2)+4*((j/2)%2));
            y|=(c>>4)<<(j*2);
        }
        q[i]=x;h[i]=y;
    }
}
