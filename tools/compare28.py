"""Verify that the gate changes neither generated tokens nor requested transfers."""
import json
from pathlib import Path
import sqlite3
import sys
from compare16 import process, signatures
from compare19 import check
from compare21 import widths
from trace_groups import summarize

saved = ["v28-"+k for k in ("ref","bias","bias2","ref2")]
live = ["v4-v28-live-bias-"+c for c in "ab"]
previous = ["v4-v27-live-lanes-"+c for c in "ab"]

def pair(labels,agent=False):
    check(labels,agent,"--bias-gate","bias")
    widths(labels)
    for label in labels:
        folder,meta=process(label)
        assert "--multi-row" in meta["args"]
        assert "--share-head" not in meta["args"]
        records=signatures(folder,"lane_mixer=")
        assert len(records)==1
        if records:
            assert records[0].startswith("lane_mixer=78 bytes=166133760 ms=")
            print(label,records[0])

def traces():
    ref=None
    for arm in ("ref","bias"):
        tag=f"v28-{arm}32"
        summarize(tag)
        path=Path("profiles")/tag
        args=json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert args[args.index("--vocab")+1]=="32768"
        if arm=="bias":
            args.remove("--bias-gate")
        assert process("v28-"+arm)[1]["sha256"]==json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))["Hash"].lower()
        db=sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.end-k.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            WHERE s.value IN ('packedHead','laneHC','injectPack','downVector','wideDown','blockInjectNorm',
                              'rowDown','jointPanel','tiledGate','blockMix') ORDER BY k.start"""))
        db.close()
        names={"tiledGate"}
        assert sum(r[0]=="tiledGate" for r in rows)==160
        assert sum(r[0]=="laneHC" for r in rows)==312
        layout=[r[:4] for r in rows]
        if ref is None:
            ref=args,layout
        assert ref==(args,layout)
        for k in sorted(names):
            ms=[r[-1]/1e6 for r in rows if r[0]==k]
            print(k,len(ms),round(sum(ms),5))
        print("Gate ms",sum(r[-1] for r in rows if r[0] in names)/1e6)

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for mode in sys.argv[1:]:
        if mode=="saved":
            pair(saved)
            assert len({process(label)[1]["sha256"] for label in saved})==1
        elif mode=="fixed":
            pair(previous+live)
        elif mode=="agent":
            pair(["agent27-lane","agent28-bias"],True)
        elif mode=="traces":
            traces()
        else: raise ValueError(mode)

