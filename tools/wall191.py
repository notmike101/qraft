"""Attribute only layer-zero QKV and gate packing and projection to reuse."""
from collections import Counter, defaultdict, deque
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

from opening58 import B, read
from tiles94 import save


def trace(root=Path("profiles")):
    for version in (147,179):
        uri = (root/f"v{version}-session.sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            windows = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start"))
            names = dict(db.execute("SELECT id,value FROM StringIds"))
            for (lo,hi),sweep in zip(windows,read(B/f"v{version}-sweeps.csv"),strict=True):
                assert hi-lo==int(sweep["span_ns"])
                events,selected = [],{}
                recent = defaultdict(lambda:deque(maxlen=6))
                counts = Counter()
                pack,product = ("zipPositions","zippedPrompt") if version==147 else ("pack","signedFold")
                for i,(a,z,stream,key,x,y,g) in enumerate(db.execute("""
                        SELECT start,end,streamId,shortName,gridX,gridY,gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL
                        WHERE start>=? AND end<=? ORDER BY start""",(lo,hi))):
                    events.extend(((a,1,i),(z,-1,i)))
                    q = recent[stream]
                    q.append((names[key],i,a,z,(x,y,g)))
                    if (x,y,g)!=(4,16,192) or names[key]!=product:
                        continue
                    counts["total"]+=1
                    if [r[0] for r in q]!=["expand","normalize","downActivated","upCombined",pack,product]:
                        continue
                    assert q[-2][-1]==(8,64,1)
                    counts["calls"]+=1
                    for name,idx,start,end,grid in list(q)[-2:]:
                        stage = "pack" if name==pack else "product"
                        selected[idx] = stage
                        counts[stage+"_ns"]+=end-start
                for table in ("MEMCPY","MEMSET"):
                    for a,z in db.execute(f"SELECT start,end FROM CUPTI_ACTIVITY_KIND_{table} WHERE start>=? AND end<=?",(lo,hi)):
                        events.extend(((a,1,-1),(z,-1,-1)))
                active = set()
                copies = 0
                prev = lo
                for t,delta,key in sorted(events):
                    if t>prev and len(active)==1:
                        tag = selected.get(next(iter(active)))
                        if tag:
                            counts[tag+("_copy_ns" if copies else "_alone_ns")]+=t-prev
                    if key==-1:
                        copies+=delta
                    elif delta>0:
                        active.add(key)
                    else:
                        active.remove(key)
                    prev = t
                assert not active and copies==0
                yield dict(version=version,start_token=sweep["start_token"],
                           **{k:counts[k] for k in ("total","calls","pack_ns","product_ns","pack_alone_ns",
                                                  "product_alone_ns","pack_copy_ns","product_copy_ns")})


def check():
    it = iter(read(B/"v191-review.csv"))
    for v in (147,179):
        total = Counter()
        for sweep in read(B/f"v{v}-sweeps.csv"):
            r = {k:int(x) for k,x in next(it).items()}
            assert (r["version"],r["start_token"])==(v,int(sweep["start_token"]))
            assert r["calls"]==int(sweep["chunks"]) and r["total"]==30*r["calls"]
            for tag in ("pack","product"):
                assert 0<r[tag+"_alone_ns"]<=r[tag+"_ns"]-r[tag+"_copy_ns"]<=r[tag+"_ns"]
            total.update(r)
        assert total["calls"]==751
        print(v,total)
    assert next(it,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export needs private Systems captures.")
    if sys.argv[1:]:
        save(191,"review",list(trace()))
    check()
