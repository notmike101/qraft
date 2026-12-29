"""Verify both routed permutations against the ordered FP32 reduction tree.

Each leaf denotes (route within tile, output row within warp, K lane).
Nested tuples retain left and right child order through the XOR tree.
"""
import sys


def tree(route, row, distance=1, lane=0):
    if distance == 32:
        return route, row, lane
    return (tree(route,row,2*distance,lane),
            tree(route,row,2*distance,lane+distance))


def ordered(lane, distance, local, peer):
    # Match scatter.cuh, including the operand order for upper lanes.
    return (peer,local) if lane & distance else (local,peer)


def packed_rows():
    # Independent of the reader. Exercise all 512 features of both producer
    # widths, including each alignment of the first tile modulo four.
    for width in (16,32):
        for tile in (0,1,2,3):
            panel = {}
            for route in range(width):
                for col in range(512):
                    group = (tile*2+route//4) ^ ((col>>4)&1)
                    component = route%4 ^ ((col>>2)&3)
                    key = group,col,component
                    assert key not in panel
                    panel[key] = route
            for route in range(width):
                for col in range(512):
                    assert panel[tile*2+route//4,col,route%4]==route^((col%32)//4)


def check(bits=1):
    assert bits in (1,3)
    if bits==3:
        packed_rows()
    for size in range(13,17):
        outputs = {}
        for base in (0,8):
            lanes = []
            for lane in range(32):
                partial = []
                for j in range(32):
                    if bits==1:
                        group = (base//4+j//16) ^ (lane//16)
                        route = 4*group+j//4%4
                    else:
                        route = (base+j//4) ^ (lane//4)
                    assert base<=route<base+8
                    partial.append((route,j%4,lane))
                lanes.append(partial)
            for stage,d in enumerate((16,8,4,2,1)):
                if stage<bits:
                    lanes = [[ordered(l,d,lanes[l][j],lanes[l^d][j+d])
                              for j in range(d)] for l in range(32)]
                else:
                    lanes = [[ordered(l,d,lanes[l][j+(l&d)],lanes[l^d][j+(l&d)])
                              for j in range(d)] for l in range(32)]
            for l,(value,) in enumerate(lanes):
                route,row = base+l//4,l%4
                if route<size:
                    key = route,row
                    assert key not in outputs
                    outputs[key] = value
        assert outputs=={(route,row):tree(route,row) for route in range(size) for row in range(4)}
    print(bits,"permuted stages, ordered reduction trees matched at occupancies 13 through 16")


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise SystemExit("Run with assertions and no arguments")
    check()
    check(3)
