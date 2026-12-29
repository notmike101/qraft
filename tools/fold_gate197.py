"""Check an input permutation for the gate grid. No model or GPU required."""
from collections import Counter
import sys

from fold_routes import ordered, tree
from opening58 import B, read


def group(i,offset,count,lane,bits):
    # i is an absolute float4 group. Expert starts need not be even tiles.
    if count-(offset//16)*16<13:
        return i
    rel = 2*((offset//8)%2)+i%2
    mask = (lane>>3) & (2 if bits==1 else 3)
    return i-rel+(rel^mask)


def check_lists(bits):
    # Pairs have two adjacent tiles. Check every residue, both base
    # parities, an unmatched single and the end of each long expert.
    for count in (*range(1,66),*range(2016,2049)):
        for base in (0,2):
            regular = (count+3)//8
            stop = base+regular*2
            for lane in (0,8,16,24):
                dest = [group(i,(i-base)//2*8,count,lane,bits) for i in range(base,stop)]
                assert sorted(dest)==list(range(base,stop))
                if regular%2:
                    assert dest[-2:]==[stop-2,stop-1]


def check_trees(bits,width):
    # One gate and one up projection per half. Both write the original
    # ordered outputs, including slots that will be discarded as padding.
    for base in (0,2):
        for half in range(width//16):
            for branch in (0,1):
                lanes = []
                for l in range(32):
                    regs = []
                    for j in range(32):
                        pos = 16*half+(j//8)*4+j%4
                        # XOR within the four float4 groups is self-inverse.
                        src = group(base+pos//4,pos//8*8,width,l,bits)-base
                        regs.append((4*src+j%4,2*branch+j//4%2,l))
                    lanes.append(regs)
                for stage,d in enumerate((16,8,4,2,1)):
                    def add(l,j):
                        a,b = (j,j+d) if stage<bits else (j+(l&d),)*2
                        return ordered(l,d,lanes[l][a],lanes[l^d][b])
                    lanes = [[add(l,j) for j in range(d)] for l in range(32)]
                for l,(out,) in enumerate(lanes):
                    assert out==tree(16*half+(l//8)*4+l%4,2*branch+l//4%2)


def check():
    counts = Counter()
    for r in read(B/"v183-tiles.csv"):
        if r["parts"]=="8":
            for w in (16,32):
                counts[w]+=int(r[f"tiles{w}"])
    assert 2*counts[32]+counts[16]==3386289
    for bits in (1,2):
        check_lists(bits)
        for w in (16,32):
            check_trees(bits,w)
            # Two selects per butterfly, two projections per group of 16.
            # This counts source operations. It excludes producer overhead.
            reductions = counts[w]*64*4*(w//16)*2
            print(bits,w,counts[w],"panels,",reductions,"reductions,",
                  reductions*2*sum((16,8)[:bits]),"potential warp selects")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise SystemExit("Enable assertions. No arguments.")
    check()
