"""Audit ordered target work for the two separately switchable warp reductions."""
import json
import sqlite3
import sys
from pathlib import Path
from compare16 import process, signatures
from compare18 import compare
from compare21 import widths
from trace_groups import summarize

SWITCHES = ("--finish-gate","--finish-panel")
SAVED = ["v33-"+x for x in ("ref","panel","both","both2","panel2","ref2")]
LIVE = ["v4-v33-live-reduce-"+x for x in "ab"]
PREVIOUS = ["v4-v32-live-window-"+x for x in "ab"]

def pair(labels, agent=False):
    compare(labels,agent,SWITCHES)
    widths(labels)
    expected = None
    for label in labels:
        root,meta = process(label)
        args = meta["args"][1:]
        if agent:
            args[args.index("--agent-session")+1]="history"
        joint = "both" in label or "reduce" in label
        panel = joint or "panel" in label
        for name,value in zip(SWITCHES,(joint,panel)):
            assert args.count(name)==int(value)
            if value:
                args.remove(name)
        assert signatures(root,"finish_gate=")==([f"finish_gate={int(joint)} finish_panel=1"] if panel else [])
        assert signatures(root,"finish_down=")==["finish_down=1 tensor_window=1"]
        assert "--bias-gate" in args and "--joint-panels" in args
        if "--fresh" in args:
            assert args==json.loads(Path("benchmarks/v32-args.json").read_bytes())
        fields=("seed","visible","eos","rounds","accepted","proposals","rollbacks","fallbacks")
        rows=[dict(x.split("=") for x in line.split()) for line in signatures(root,"run=")]
        work=[tuple(row[k] for k in fields) for row in rows]
        states=signatures(root,("widths_123468 ","kv_misses=","bank_steps=","agent_done=",
                                "expert_cache ","relocate ","sweep_space="))
        assert len(work)==len(signatures(root,"widths_123468 "))==(4 if agent else 6)
        if expected is None:
            expected=args,work,states
        assert expected==(args,work,states),label
    print("Equal scheduling, acceptance, stop conditions, expert fills and KV requests")

def traces():
    ref=None
    for arm in ("ref","both"):
        label="v33-"+arm
        tag=label+"32"
        path=Path("profiles")/tag
        summarize(tag)
        args=json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert args[args.index("--vocab")+1]=="32768"
        if arm=="both":
            for option in SWITCHES:
                args.remove(option)
        assert process(label)[1]["sha256"]==json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))["Hash"].lower()
        db=sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.end-k.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
        db.close()
        # Width determines gate grids. Panel grid and thread counts may change.
        dims=[r[:4] for r in rows if r[0]=="tiledGate"]
        assert len(dims)==160
        if ref is None: ref=args,dims
        assert ref==(args,dims)
        for name,count in (("tiledGate",160),("jointPanel",160),("rowDown",160),("draftTile",144)):
            durations=[r[4] for r in rows if r[0]==name]
            assert len(durations)==count
            print(name,count,round(sum(durations)/1e6,4),"ms")

def blocks():
    profile,rollback=[Path("results/v33-"+s+".log").read_text(encoding="utf-8-sig")
                      for s in ("profile","rollback")]
    for width in (1,2,3,4,6,8):
        assert f"exact width={width} logits=5959680" in profile
    assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in rollback
    assert "verified forced loads=29966 plane comparisons=89898" in rollback
    print("All widths, rollback cases and forced expert loads passed")

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for name in sys.argv[1:]:
        if name=="control": pair(PREVIOUS+["v33-control"])
        elif name=="blocks": blocks()
        elif name=="saved":
            pair(SAVED)
            assert len({process(k)[1]["sha256"] for k in SAVED})==1
        elif name=="traces": traces()
        elif name=="fixed":
            pair(PREVIOUS+["v33-control"]+LIVE)
            assert len({process(k)[1]["sha256"] for k in SAVED+LIVE})==1
        elif name=="agent":
            pair(["agent32-window","agent33-reduce"],True)
            assert process("agent33-reduce")[1]["sha256"]==process(SAVED[0])[1]["sha256"]
        else: raise ValueError(name)
