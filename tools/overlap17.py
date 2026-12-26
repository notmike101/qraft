"""Measure actual overlap and launch order in the four-round Systems diagnostic."""
from pathlib import Path
import sqlite3
import sys
from collections import Counter
import trace_groups


def audit(tag):
    trace_groups.summarize(tag)
    uri = Path("profiles",tag+".sqlite").resolve().as_uri()+"?mode=ro"
    db = sqlite3.connect(uri,uri=True)
    kernels = list(db.execute("""SELECT k.start,k.end,s.value,k.gridZ,k.streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        ORDER BY k.start"""))
    db.close()
    fills = [r for r in kernels if r[2] in ("copyPlanes","loadPackedBank")]
    split = any(r[2]=="copyPlanes" for r in fills)
    first = [r for r in fills if not split or r[3]==2]
    second = [r for r in fills if split and r[3]==1]
    ups = [r for r in kernels if r[2]=="dualRoutes"]
    downs = [r for r in kernels if r[2]=="pairedDown"]
    assert len(ups)==len(downs)==len(first)==160
    if split:
        assert len(second)==len(first)
    print("fill kernel, grid Z, stream",dict(Counter(r[2:] for r in fills)))
    overlap = []
    # Systems timestamps can overlap slightly even on stream 14 alone.
    # Check start order and report minimum signed gaps separately.
    gaps = []
    active = 0
    for i,(init,up,down) in enumerate(zip(first,ups,downs)):
        # Graph replay may put the up projection on the extra stream.
        assert init[0]<up[0]<down[0]
        if not split:
            assert init[4]==up[4]==down[4]
        gaps.append((up[0]-init[1],down[0]-up[1]))
        if i:
            assert downs[i-1][1]<=init[0]
        active += init[1]-init[0]
        if split:
            last=second[i]
            assert init[0]<last[0]<down[0] and last[4]!=up[4]
            gaps[-1] += (last[0]-init[1],down[0]-last[1])
            active += last[1]-last[0]
            overlap.append(max(0,min(last[1],up[1])-max(last[0],up[0])))
    print("ordered",len(first),"launch sequences")
    print("min gap ns init to up, up to down, optional init to copy, copy to down",list(map(min,zip(*gaps))))
    print("fill total ms",round(active/1e6,4),"overlap with gate/up ms",round(sum(overlap)/1e6,4),
          "overlaps >5us",sum(v>5000 for v in overlap),"exposed fill ms",round((active-sum(overlap))/1e6,4))
    print("windows >5us",sum(r[1]-r[0]>5000 for r in first))
    print("fill through down ms",round(sum(d[1]-a[0] for a,d in zip(first,downs))/1e6,4))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("require assertions")
    for tag in sys.argv[1:]:
        audit(tag)
