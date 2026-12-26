"""Audit target fidelity with warp reductions and TF32 proposal attention."""
import json,sqlite3,sys
from pathlib import Path
from compare16 import process,signatures
from compare18 import compare
from compare21 import widths
from trace_groups import summarize

saved=["v32-"+arm for arm in ("ref","down","both","both2","down2","ref2")]
live=["v4-v32-live-window-"+c for c in "ab"]
previous=["v4-v30-live-six-"+c for c in "ab"]

def pair(labels,agent=False):
    switches=("--finish-down","--tensor-window")
    compare(labels,agent,switches)
    widths(labels)
    ref=None
    workloads={}
    for label in labels:
        root,meta=process(label)
        args=meta["args"][1:]
        head="both" in label or "window" in label
        down=head or "down" in label
        if agent: args[args.index("--agent-session")+1]="history"
        for flag,enabled in zip(switches,(down,head)):
            assert args.count(flag)==int(enabled)
            if enabled: args.remove(flag)
        assert "--bias-gate" in args and "--draft-tiles" in args and "--share-head" not in args
        assert signatures(root,"signed_six ")==["signed_six down=1 head=1"]
        assert signatures(root,"finish_down=")==([f"finish_down=1 tensor_window={int(head)}"] if down else [])
        cols=("seed","visible","eos","rounds","accepted","proposals","rollbacks","fallbacks")
        work=[tuple(dict(x.split("=") for x in line.split())[k] for k in cols)
              for line in signatures(root,"run=")]
        states=signatures(root,("widths_123468 ","kv_misses=","bank_steps=","agent_done=",
                                "expert_cache ","relocate ","sweep_space="))
        assert len(work)==len(signatures(root,"widths_123468 "))==(4 if agent else 6)
        if ref is None: ref=args
        assert ref==args,label
        assert workloads.setdefault(head,(work,states))==(work,states),label
    print("Matched settings and outputs across all arms. Matched schedules and transfers within each draft mode.")

def traces():
    control=None
    for arm in ("ref","both"):
        tag=f"v32-{arm}32"
        summarize(tag)
        path=Path("profiles")/tag
        args=json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert args[args.index("--vocab")+1]=="32768"
        if arm=="both":
            args.remove("--finish-down")
            args.remove("--tensor-window")
        assert process("v32-"+arm)[1]["sha256"]==json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))["Hash"].lower()
        db=sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.end-k.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
        db.close()
        dims=[r[:4] for r in rows if r[0]=="tiledGate"]
        assert len(dims)==160
        if control is None: control=args,dims
        assert control==(args,dims)
        assert sum(r[0]=="draftTile" for r in rows)==144
        for kind,names,count in (("Down",("rowDown",),160),("Head",("signedHead","wideSix"),4),
                                 ("QK",("groupDots" if arm=="ref" else "windowDots",),20),
                                 ("PV",("gatherValues" if arm=="ref" else "windowValues",),20)):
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
            pair(["agent30-six","agent32-window"],True)
            assert process("agent32-window")[1]["sha256"]==process(live[0])[1]["sha256"]
        elif arg=="traces": traces()
        else: raise ValueError(arg)
