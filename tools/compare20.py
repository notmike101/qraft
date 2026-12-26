"""Compare identical visible work with fused vs separate projection grids."""
from pathlib import Path
import sqlite3
import sys
import json
from compare19 import check
from trace_groups import summarize


def compare(labels,agent=False):
    check(labels,agent,"--joint-panels","joint")


def traces():
    ref=None
    for tag in ("v19-gate32","v20-joint32"):
        path=Path("profiles")/tag
        summarize(tag)
        args=json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
        db=sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.end-k.start
                 FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
        work=[r[:-1] for r in rows if r[0] in ("tiledGate","pairedDown","packedHead")]
        assert len(work)==324 and args[args.index("--vocab")+1]=="32768"
        joint=tag=="v20-joint32"
        assert ("--joint-panels" in args)==joint
        sig=([x for x in args if x!="--joint-panels"],work)
        if ref is None: ref=sig
        assert ref==sig
        assert sum(r[0]=="jointPanel" for r in rows)==(160 if joint else 0)
        assert sum(r[0]=="packedMatrix" and r[1] in (16,128) for r in rows)==(0 if joint else 200)
        for name in ("jointPanel","panelQ8","packedMatrix","packInputs","tiledGate","pairedDown"):
            ks=[r[-1] for r in rows if r[0]==name]
            print(name,len(ks),round(sum(ks)/1e6,4),"ms")
        db.close()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for arg in sys.argv[1:]:
        if arg=="saved":
            compare(["v20-"+n for n in ("base","joint","joint2","base2")])
        elif arg=="fixed":
            compare([f"v4-{t}-{p}" for t in ("v19-live-gate","v20-live-joint") for p in "ab"])
        elif arg=="agent":
            compare(["agent19-gate","agent20-joint"],True)
        elif arg=="invoices":
            check(["agent20-invoices-long","agent20-invoices-tiles"],True,"--static-q8","tiles")
        elif arg=="trace":
            traces()
        else:
            raise ValueError(arg)
