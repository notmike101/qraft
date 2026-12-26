#pragma once
// Reuse one 256-value activation block for multiple gate and up channels.
template<int Type,int Count,int Rows,int U,int Mode>
__device__ __forceinline__ void gateRows(B w,size_t stride,C input,F out,int slot,int mate,int row) {
    int lane=threadIdx.x&31;
    int ids[4]={slot,mate&255,(mate>>8)&255,(mate>>16)&255};
    constexpr int bytes=Type==Q4K?144:176;
    float g[Rows][Count]={},u[Rows][Count]={};
#pragma unroll U
    for (int k=0;k<8;k++) {
        float a[Count][8];
#pragma unroll
        for (int i=0;i<Count;i++)
#pragma unroll
            for (int j=0;j<8;j++)
                a[i][j]=input[ids[i]/8*2048+256*k+32*j+lane];
#pragma unroll
        for (int r=0;r<Rows;r++) {
            B p=w+((row+r)*8+k)*bytes;
            PackedExpertTile<Type> gate(p,lane),up(p+stride,lane);
#pragma unroll
            for (int j=0;j<8;j++) {
                float v=gate.template decode<Mode>(j);
                float z=up.template decode<Mode>(j);
#pragma unroll
                for (int i=0;i<Count;i++) {
                    g[r][i]+=a[i][j]*v;
                    u[r][i]+=a[i][j]*z;
                }
            }
        }
    }
#pragma unroll
    for (int r=0;r<Rows;r++)
#pragma unroll
        for (int i=0;i<Count;i++) {
            float a=warpSum(g[r][i]), b=warpSum(u[r][i]);
            if (!lane && (i!=3 || ids[3]!=ids[2]))
                out[(ids[i]/8)*9216+(ids[i]%8)*512+row+r]=silu(a)*b;
        }
}
template<int Type,int Threads,int Blocks,int Rows,int U,int Mode>
__global__ void __launch_bounds__(Threads,Blocks) rowGate(
        Bank bank,B g,B u,C x,F out,const int *ids,const int *peer,int routes) {
    int slot=sharedSlot<2,2>(routes);
    int row=(blockIdx.x*(Threads/32)+threadIdx.x/32)*Rows;
    if (slot>=routes) {
        int first=2*(slot-routes),tokens=routes/8;
#pragma unroll 1
        for(int r=0;r<Rows;r++) {
            float a[2]={},b[2]={};
            sharedBatchDot<2048,512,2048,2,8>(g,x,row+r,first,tokens,a);
            sharedBatchDot<2048,512,2048,2,8>(u,x,row+r,first,tokens,b);
#pragma unroll
            for(int i=0;i<2;i++)
                if (!(threadIdx.x&31) && first+i<tokens)
                    out[(first+i)*9216+4096+row+r]=silu(a[i])*b[i];
        }
        return;
    }
    int mate=peer[slot];
    if (mate<0) return;
    B w=bank.base+size_t(ids[slot])*bank.gate;
    size_t stride=bank.offset(1,bank.slots);
    if(mate==slot) gateRows<Type,1,Rows,U,Mode>(w,stride,x,out,slot,mate,row);
    else if(mate<256) gateRows<Type,2,Rows,U,Mode>(w,stride,x,out,slot,mate,row);
    else gateRows<Type,4,Rows,U,Mode>(w,stride,x,out,slot,mate,row);
}
