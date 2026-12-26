"""Audit scalar paths and measure actual phase costs separately from output rate."""
from pathlib import Path
import sqlite3
import json
import sys
from compare16 import signatures,process
from compare19 import check
from trace_groups import summarize
from width20 import prices


def costs():
    tables={k:prices("v21-single-"+k) for k in ("ref","gate","overlap")}
    for w in (1,2,3,4,6,8):
        ref,gate,overlap=[t[w] for t in tables.values()]
        print(w,"ms per verification",round(ref,4),round(gate,4),round(overlap,4),
              "gate %",round(100*(gate/ref-1),2),"additional overlap %",round(100*(overlap/gate-1),2))


def widths(labels):
    for label in labels:
        root,_=process(label)
        rows=[dict(item.split("=") for item in l.split()[1:]) for l in signatures(root,"width_cost ")]
        print(label)
        for w in ("1","2","3","4","6","8"):
            selected=[r for r in rows if r["width"]==w]
            n=sum(int(r["rounds"]) for r in selected)
            if n: print(w,n,*[round(sum(float(r[k]) for r in selected)/n,4) for k in ("total_ms","verify_ms")])


def pair(labels,agent=False):
    check(labels,agent,"--single-gate","pair",("--static-q8",))
    widths(labels)


def trace():
    ref=None
    for tag in ("v21-scalar-ref","v21-scalar-pair"):
        base=Path("profiles")/tag
        summarize(tag)
        flags=json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert flags[flags.index("--width-ms")+1]=="9.9,0,1000,0,1000,0"
        args=[arg for arg in flags if arg!="--single-gate"]
        if ref is None: ref=args
        assert ref==args
        db=sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        records=dict(db.execute("""SELECT s.value,group_concat(k.end-k.start)
                     FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id GROUP BY s.value"""))
        db.close()
        for name in ["gdnInput","upActivation","singleGate","jointDown","copyPlanes","packedHead"]:
            samples=list(map(int,records[name].split(","))) if name in records else []
            print(name,len(samples),round(sum(samples)/1e6,4),"ms")
            expected=120 if name=="gdnInput" else 4 if name=="packedHead" else 160
            if name==("upActivation" if tag.endswith("pair") else "singleGate"): expected=0
            assert len(samples)==expected


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for op in sys.argv[1:]:
        if op=="costs": costs()
        elif op=="trace": trace()
        elif op=="saved":
            labels=["v21-"+k for k in ("ref","pair","pair2","ref2")]
            check(labels,False,"--single-gate","pair")
            widths(labels)
        elif op=="agent":
            labels=["agent20-joint","agent21-pair"]
            pair(labels,True)
        elif op=="diagnostic":
            check(["agent21-pair","agent21-demand"],True,"--audit-experts","demand",
                  (str(Path("results")/"agent21-demand-routes.bin"),))
        elif op=="fixed":
            pair([f"v4-{tag}-{i}" for tag in ("v20-live-joint","v21-live-pair") for i in "ab"])
        else: raise ValueError(op)
