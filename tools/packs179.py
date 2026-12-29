"""Match each large Q8 kernel to its actual input pack on the same stream."""
from collections import Counter
from contextlib import closing
import sqlite3
import sys

from opening58 import B, read
from phase142 import SHAPES
from session179 import VERSIONS, save


def trace(v,base):
    with closing(sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        names = {i:s.replace("(int)","").replace("(bool)","").split(">")[0]+">"
                 for i,s in db.execute("SELECT id,value FROM StringIds")}
        windows = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start")
        for (lo,hi),sweep in zip(windows,read(B/f"v{v}-sweeps.csv"),strict=True):
            # Boundaries are half-open. Count sole-kernel intervals
            # independently of any concurrent device copies.
            previous = {}
            stages = {}
            events = []
            launch = {}
            for i,(a,b,stream,symbol,x,y,z) in enumerate(db.execute("""
                    SELECT start,end,streamId,demangledName,gridX,gridY,gridZ
                    FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=? ORDER BY start""",(lo,hi))):
                events.extend(((a,1,i),(b,-1,i)))
                name = names[symbol]
                if (x,y)==(4,16) and z in (32,128,192) and name.startswith(
                        ("void signed_fold::signedFold<","void zippedPrompt<2048,","void zippedPrompt<4096,")):
                    n,m = 4096 if z==32 else 2048,64*z
                    want = (f"void signed_fold::signedFold<{n}, 4>" if v==179 else
                            f"void zippedPrompt<{n}, 4, 4, 16, 4, 3, 0, 128, 0>")
                    assert name==want,(name,want)
                    j,start,end,packer,grid = previous[stream]
                    expected = (f"void prompt_fold::pack<{n}, {n}, 4>" if v==179 else
                                f"void zipPositions<4, {n}, {n}>")
                    assert packer==expected and grid==(n//256,64,1) and start<a
                    assert j not in stages
                    stages[j],stages[i] = (m,"pack"),(m,"product")
                    launch.setdefault(m,Counter()).update(calls=1,pack_ns=end-start,product_ns=b-a,gap_ns=max(0,a-end),
                                                         overlap_ns=max(0,end-a))
                previous[stream] = i,a,b,name,(x,y,z)
            active = set()
            last = lo
            for t,delta,i in sorted(events):
                if len(active)==1 and t>last:
                    key = next(iter(active))
                    if key in stages:
                        m,step = stages[key]
                        launch[m][step+"_sole_ns"] += t-last
                if delta==1:
                    active.add(i)
                else:
                    active.remove(i)
                last = t
            assert not active
            for n,m,_ in SHAPES:
                r = launch[m]
                yield dict(version=v,start_token=sweep["start_token"],inputs=n,outputs=m,
                           **{k:r[k] for k in ("calls","pack_ns","product_ns","gap_ns","overlap_ns","pack_sole_ns","product_sole_ns")})


def check():
    data = iter(read(B/"v179-packs.csv"))
    for v in VERSIONS:
        totals = Counter()
        products = read(B/f"v{v}-products.csv")
        for sweep in read(B/f"v{v}-sweeps.csv"):
            for n,m,freq in SHAPES:
                r = {k:int(x) for k,x in next(data).items()}
                t = int(sweep["start_token"])
                assert (r["version"],r["start_token"],r["inputs"],r["outputs"])==(v,t,n,m)
                ref, = (p for p in products if (int(p["start_token"]),int(p["inputs"]),int(p["outputs"]))==(t,n,m))
                assert r["calls"]==int(ref["calls"])==int(sweep["chunks"])*freq
                assert r["product_ns"]==int(ref["elapsed_ns"]) and min(r["gap_ns"],r["overlap_ns"])>=0
                for stage in ("pack","product"):
                    assert 0<=r[stage+"_sole_ns"]<=r[stage+"_ns"]
                totals.update(r)
        assert totals["calls"]==60080
        print(v,"pack / product / gap / overlap / sole pack / sole product seconds",
              *(round(totals[k]/1e9,6) for k in ("pack_ns","product_ns","gap_ns","overlap_ns","pack_sole_ns","product_sole_ns")))
    assert next(data,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires both Systems traces.")
    if sys.argv[1:]:
        save("packs",[r for v,base in VERSIONS.items() for r in trace(v,base)])
    check()
