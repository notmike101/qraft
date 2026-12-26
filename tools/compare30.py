"""Audit target fidelity with the signed Q6 projections."""
import json,sqlite3,sys
from pathlib import Path
from compare16 import process,signatures
from compare18 import compare
from compare21 import widths
from trace_groups import summarize

saved=["v30-"+arm for arm in ("ref","down","both","both2","down2","ref2")]
live=["v4-v30-live-six-"+c for c in "ab"]
previous=["v4-v29-live-tiles-"+c for c in "ab"]

def pair(labels,agent=False):
    switches=("--signed-down","--signed-head")
    compare(labels,agent,switches)
    widths(labels)
    ref=None
    for label in labels:
        root,meta=process(label)
        args=meta["args"][1:]
        head="both" in label or "six" in label
        down=head or "down" in label
        if agent: args[args.index("--agent-session")+1]="history"
        for flag,enabled in zip(switches,(down,head)):
            assert args.count(flag)==int(enabled)
            if enabled: args.remove(flag)
        assert "--bias-gate" in args and "--draft-tiles" in args and "--share-head" not in args
        assert signatures(root,"signed_six ")==([f"signed_six down=1 head={int(head)}"] if down else [])
        cols=("seed","visible","eos","rounds","accepted","proposals","rollbacks","fallbacks")
        work=[tuple(dict(x.split("=") for x in line.split())[k] for k in cols)
              for line in signatures(root,"run=")]
        states=signatures(root,("widths_123468 ","kv_misses=","bank_steps=","agent_done=",
                                "expert_cache ","relocate ","sweep_space="))
        assert len(work)==len(signatures(root,"widths_123468 "))==(4 if agent else 6)
        if ref is None: ref=args,work,states
        assert ref==(args,work,states),label
    print("Matched settings, filled pages, schedules, proposals and rollbacks")

def traces():
    control=None
    for arm in ("ref","both"):
        tag=f"v30-{arm}32"
        summarize(tag)
        path=Path("profiles")/tag
        args=json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert args[args.index("--vocab")+1]=="32768"
        if arm=="both":
            args.remove("--signed-down")
            args.remove("--signed-head")
        assert process("v30-"+arm)[1]["sha256"]==json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))["Hash"].lower()
        db=sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.end-k.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
        db.close()
        dims=[r[:4] for r in rows if r[0]=="tiledGate"]
        assert len(dims)==160
        if control is None: control=args,dims
        assert control==(args,dims)
        assert sum(r[0]=="draftTile" for r in rows)==144
        for kind,names,count in (("Down",("rowDown",),160),("Head",("packedHead",) if arm=="ref" else ("signedHead","wideSix"),4)):
            kernels=[r for r in rows if r[0] in names]
            print(kind,len(kernels),sum(r[4] for r in kernels)/1e6,"ms")
            assert len(kernels)==count
if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for arg in sys.argv[1:]:
        if arg=="saved":
            pair(saved)
            assert len({process(label)[1]["sha256"] for label in saved})==1
        elif arg=="fixed":
            pair(previous+live)
            assert len({process(label)[1]["sha256"] for label in live+saved})==1
        elif arg=="agent":
            pair(["agent29-tiles","agent30-six"],True)
            assert process("agent30-six")[1]["sha256"]==process(live[0])[1]["sha256"]
        elif arg=="traces": traces()
        else: raise ValueError(arg)

