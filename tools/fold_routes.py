"""Check the proposed 16-route reader permutation before a CUDA experiment.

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


def check():
    for size in range(13,17):
        outputs = {}
        for base in (0,8):
            lanes = []
            for lane in range(32):
                # Switch float4 groups within each original eight-route tile.
                # Lanes 16..31 get the second float4 first.
                partial = []
                for j in range(32):
                    group = (base//4+j//16) ^ (lane//16)
                    route = 4*group+j//4%4
                    assert base<=route<base+8
                    partial.append((route,j%4,lane))
                lanes.append(partial)
            lanes = [[ordered(l,16,lanes[l][j],lanes[l^16][j+16]) for j in range(16)] for l in range(32)]
            for d in (8,4,2,1):
                lanes = [[ordered(l,d,lanes[l][j+(l&d)],lanes[l^d][j+(l&d)])
                          for j in range(d)] for l in range(32)]
            for l,(value,) in enumerate(lanes):
                route,row = base+l//4,l%4
                if route<size:
                    key = route,row
                    assert key not in outputs
                    outputs[key] = value
        assert outputs=={(route,row):tree(route,row) for route in range(size) for row in range(4)}
    print("16-route permutation preserves all ordered reduction trees at occupancies 13 through 16")


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise SystemExit("Run with assertions and no arguments")
    check()
