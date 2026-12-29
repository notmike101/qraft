"""Price a temporary signed 16-bit Q6_K product panel from actual v147 routed counts."""
import sys

from opening58 import B, digest, read
from reuse82 import visits
from session147 import BASE
from tiles94 import save

CELLS = 2048*512
PLANE = CELLS*2


# Reuse only the trailing bytes of the eight-chunk attention loan. Retain the
# original compact planes and their FP16 block scales for all dispatches.
def spare(cap):
    n = 2048
    rows = 2*(n+96)
    allocations = (rows*2048*4*4,4*(256+n*256+3*(n+256)+2),4*(3+rows//4+256),
                   n*256*4,n*8*4,n*8*4,n*4)
    used = sum((b+255)//256*256 for b in allocations)
    return 256*4*(16*33*258+(cap+3)//4)-used


def groups():
    return [r for r in read(B/"v145-groups.csv")
            if r["wide"]=="1" and r["parts"]=="8" and int(r["layer"])>=16]


def capture():
    import numpy as np
    raw = BASE.with_suffix(".bin").read_bytes()
    ref, = [r for r in read(B/"v147-checks.csv") if r["item"]=="routes"]
    assert digest(raw)==ref["sha256"]
    routes = np.frombuffer(raw,np.uint8).reshape(40,192574,8)
    table = np.array([visits(i)[0] for i in range(2049)])
    for r in groups():
        start,l,n = (int(r[k]) for k in ("start","layer","windows"))
        ids = routes[l,start:start+2048*n]
        assert np.all(np.diff(np.sort(ids.astype(np.int16),axis=1),axis=1)>0)
        flat = ids.reshape(n,-1).astype(np.int32)+256*np.arange(n)[:,None]
        counts = np.bincount(flat.ravel(),minlength=n*256).reshape(n,256)
        pairs = np.sort(table[counts],axis=1)[:,::-1]
        assert pairs.sum()==int(r["down_pairs"])
        # Ranks come from the current window only, after routing. Keep no IDs.
        yield dict(start=start,layer=l,windows=n,pairs=int(pairs.sum()),
                   **{f"rank{i+1}":int(x) for i,x in enumerate(pairs[:,:21].sum(0))})


def check():
    rows = read(B/"v172-ranks.csv")
    assert len(rows)==72
    for r,g in zip(rows,groups(),strict=True):
        assert all(r[k]==g[k] for k in ("start","layer","windows"))
        assert r["pairs"]==g["down_pairs"]
        ranked = [int(r[f"rank{i+1}"]) for i in range(21)]
        assert sorted(ranked,reverse=True)==ranked and ranked[-1]>=0
        assert 0<sum(ranked)<=int(r["pairs"])<=1072*int(r["windows"])
    stages = [r for r in read(B/"v147-stages.csv") if r["chunks"]=="8" and r["down"]=="6"]
    windows = sum(int(r["windows"]) for r in rows)
    assert len(stages)==windows==93*24
    total = sum(int(r["pairs"]) for r in rows)
    seconds = sum(int(r["down16_ns"]) for r in stages)/1e9
    print("v147 review",windows,"layer windows",total,"pairs",seconds,"summed seconds")
    for cap in (150512,200960):
        print("capacity",cap,"spare bytes",spare(cap),"planes",spare(cap)//PLANE)
    assert [spare(c)//PLANE for c in (150512,200960)]==[15,21]
    for n in (1,4,8,15,21):
        covered = sum(int(r[f"rank{i+1}"]) for i in range(n) for r in rows)
        # One 210-byte compact block per 256 cells. The new path reads
        # a 512-byte product block and still reads the original half scale.
        blocks = CELLS//256
        build = n*windows*blocks*(210+512)
        extra = covered*blocks*(514-210)
        fraction = covered/total
        print(n,"planes",covered,"covered",round(100*fraction,3),"%",
              "at 10% saving, ms",round(seconds*fraction*100,2),
              "setup / additional product reads GB",round(build/1e9,3),round(extra/1e9,3))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires the original private v147 routing trace.")
    if sys.argv[1:]:
        save(172,"ranks",list(capture()))
    check()
