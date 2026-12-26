"""Compare the two shared expert schedules without changing workload."""
from pathlib import Path
import json
import sqlite3
import sys
from compare19 import check
from compare21 import widths
from trace_groups import summarize
from width20 import prices


def pair(labels,agent=False):
    extra=("--prompt-experts",) if agent or labels[0].startswith("v4-") else ()
    check(labels,agent,"--interleave-gate","inter",extra)
    widths(labels)


def trace():
    ref=None
    for tag in ("v23-ref32","v23-inter32"):
        base=Path("profiles")/tag
        summarize(tag)
        flags=json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))
        changed="inter" in tag
        assert flags[flags.index("--vocab")+1]=="32768"
        assert flags.count("--interleave-gate")==int(changed)
        args=[arg for arg in flags if arg!="--interleave-gate"]
        db=sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.start,k.end
                 FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
        db.close()
        work={"tiledGate":160,"pairedDown":160,"packedHead":4,"jointPanel":160}
        for name,n in work.items():
            selected=[r for r in rows if r[0]==name]
            assert len(selected)==n,name
            print(name,n,"kernels",sum(r[-1]-r[-2] for r in selected)/1e6,"ms")
        gates=[r for r in rows if r[0]=="tiledGate"]
        downs=[r for r in rows if r[0]=="pairedDown"]
        for g,d in zip(gates,downs,strict=True):
            b=d[2]//9
            assert d[2]==9*b and g[2]==(8*b+(b+1)//2 if b>=4 and changed else 9*b)
            assert g[1]==128 and d[1]==512 and g[3]==d[3]==128 and g[-1]<=d[-2]
        print("gate CTAs",sum(r[1]*r[2] for r in gates),
              "gate start to down end ms",sum(d[-1]-g[-2] for g,d in zip(gates,downs))/1e6)
        sig=args,[r[:4] for r in rows if r[0] in work and r[0]!="tiledGate"]
        if ref is None: ref=sig
        assert sig==ref


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for op in sys.argv[1:]:
        if op=="costs":
            for k in ("v23-page-filter","v23-interleave-gate"):
                print(k,prices(k))
        elif op=="trace": trace()
        elif op=="saved": pair(["v23-"+k for k in ("ref","inter","inter2","ref2")])
        elif op=="fixed":
            pair([f"v4-{tag}-{i}" for tag in ("v22-live-pages","v23-live-inter") for i in "ab"])
        elif op=="agent": pair(["agent22-pages","agent23-inter"],True)
        else: raise ValueError(op)
