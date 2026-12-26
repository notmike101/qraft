"""Match work across page-selection paths and time the overlap with projections."""
from pathlib import Path
import json
import sqlite3
import sys
from compare19 import check
from compare21 import widths
from trace_groups import summarize
from width20 import prices


def pair(labels,agent=False):
    check(labels,agent,"--page-filter","pages")
    widths(labels)


def trace():
    ref=None
    for tag in ("v22-ref32","v22-pages32"):
        base=Path("profiles")/tag
        summarize(tag)
        flags=json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert flags[flags.index("--vocab")+1]=="32768"
        assert flags.count("--page-filter")==int("pages" in tag)
        args=[arg for arg in flags if arg!="--page-filter"]
        db=sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.start,k.end
                 FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
        db.close()
        work={"tiledGate":160,"pairedDown":160,"packedHead":4,"jointPanel":160}
        for name,n in work.items():
            assert sum(r[0]==name for r in rows)==n,name
        sig=args,[r[:4] for r in rows if r[0] in work]
        if ref is None: ref=sig
        assert ref==sig
        selectors=["pageHistogram","pageOffsets","pageGather","registerSelect","parallelSelect"]
        for name in selectors+["scoreGroups","resolveBlock","fill","attendTile","qkvProjection"]:
            times=[r[-1]-r[-2] for r in rows if r[0]==name]
            print(name,len(times),round(sum(times)/1e6,5),"ms")
        starts=[i for i,r in enumerate(rows) if r[0]=="scoreGroups"]
        assert len(starts)==40
        total=0
        before=0
        for i,j in zip(starts,starts[1:]+[len(rows)]):
            window=rows[i+1:j]
            selection=[r for r in window if r[0] in selectors]
            assert [r[0] for r in selection]==(selectors if "pages" in tag else ["registerSelect"])
            total+=sum(r[-1]-r[-2] for r in selection)
            next_step=next(r for r in window if r[0]=="attendTile")
            before+=next_step[-2]-rows[i][-1]
        print("selector sum ms",total/1e6,"score end to attention start ms",before/1e6)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for op in sys.argv[1:]:
        if op=="costs":
            for k in ("v22-single-gate","v22-page-filter"):
                print(k,prices(k))
        elif op=="trace": trace()
        elif op=="saved": pair(["v22-"+k for k in ("ref","pages","pages2","ref2")])
        elif op=="fixed":
            pair([f"v4-{tag}-{i}" for tag in ("v21-live-pair","v22-live-pages") for i in "ab"])
        elif op=="agent": pair(["agent21-pair","agent22-pages"],True)
        elif op=="agent16": pair(["agent21-keep16","agent22-pages16"],True)
        else: raise ValueError(op)
