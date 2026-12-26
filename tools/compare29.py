"""Audit target fidelity with the dedicated BF16 Tensor Core draft."""
import json,sqlite3,sys
from pathlib import Path
from compare16 import process,signatures
from compare18 import compare
from compare21 import widths
from trace_groups import summarize

saved=["v29-"+arm for arm in ("ref","tile","tile2","ref2")]
live=["v4-v29-live-tiles-"+c for c in "ab"]
previous=["v4-v28-live-bias-"+c for c in "ab"]

def pair(labels,agent=False):
    compare(labels,agent,("--draft-tiles",))
    widths(labels)
    ref=None
    signatures_by_mode={}
    for label in labels:
        root,meta=process(label)
        args=meta["args"][1:]
        candidate="tile" in label
        assert ("--draft-tiles" in args)==candidate
        if agent: args[args.index("--agent-session")+1]="history"
        if candidate: args.remove("--draft-tiles")
        assert "--bias-gate" in args and "--share-head" not in args
        packed=signatures(root,"draft_tiles=")
        assert len(packed)==int(candidate)
        if packed: assert packed[0].startswith("draft_tiles=36 bytes=750780416 ms=")
        if ref is None: ref=args
        assert ref==args
        workloads=signatures(root,("widths_123468 ","kv_misses=","bank_steps=","agent_done="))
        assert workloads==signatures_by_mode.setdefault(candidate,workloads)

def traces():
    control=None
    for arm in ("ref","tile"):
        tag=f"v29-{arm}32"
        summarize(tag)
        path=Path("profiles")/tag
        args=json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert args[args.index("--vocab")+1]=="32768"
        if arm=="tile": args.remove("--draft-tiles")
        assert process("v29-"+arm)[1]["sha256"]==json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))["Hash"].lower()
        db=sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.end-k.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
        db.close()
        dims=[r[:4] for r in rows if r[0]=="tiledGate"]
        assert len(dims)==160
        if control is None: control=args,dims
        assert control==(args,dims)
        assert sum(r[0]=="draftTile" for r in rows)==(144 if arm=="tile" else 0)
        gemms=[r for r in rows if r[0] in ("draftTile","Kernel2") or "gemm" in r[0]]
        print("BF16 GEMM",len(gemms),sum(r[4] for r in gemms)/1e6,"ms")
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
            pair(["agent28-bias","agent29-tiles"],True)
            assert process("agent29-tiles")[1]["sha256"]==process(live[0])[1]["sha256"]
        elif arg=="traces": traces()
        else: raise ValueError(arg)
