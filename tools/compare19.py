"""Candidate vs reference, requiring identical sampling and executed work."""
import csv
from pathlib import Path
import re
import sqlite3
import statistics
import sys
from compare16 import process, signatures
from compare18 import compare

def check(labels, agent=False, switch="--byte-gate", marker="gate",additional=()):
    flags=(switch,*additional)
    compare(labels,agent,flags)
    baseline = None
    for label in labels:
        folder,meta = process(label)
        args = meta["args"][1:]
        for flag in flags:
            assert args.count(flag)==int(marker in label), (label,flag)
        if agent:
            args[args.index("--agent-session")+1]="history"
        cols = ("seed","visible","eos","rounds","accepted","proposals","rollbacks","fallbacks")
        work = [tuple(dict(x.split("=") for x in line.split())[k] for k in cols)
                for line in signatures(folder,"run=")]
        placement = signatures(folder,("expert_cache ","relocate ","kv_misses=","bank_steps=",
                                       "widths_123468 ","sweep_space=","agent_done="))
        assert len(work)==len(signatures(folder,"widths_123468 "))==(4 if agent else 6)
        sig = ([x for x in args if x not in flags],work,placement)
        if baseline is None:
            baseline = sig
        assert baseline == sig, label
    print("Matched schedules, prior settings, rollback counts, expert and KV fill requests.")


def traces():
    reference = None
    for tag,name in (("v19-reference32","dualRoutes"),("v19-gate32","tiledGate")):
        path=Path("profiles")/tag
        from trace_groups import summarize
        summarize(tag)
        db=sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.end-k.start
                 FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                 WHERE s.value in ('dualRoutes','tiledGate','pairedDown') ORDER BY k.start"""))
        assert sum(r[0]==name for r in rows)==160
        sig=[("gate" if r[0]==name else r[0],*r[1:4]) for r in rows]
        if reference is None: reference=sig
        assert sig==reference
        for kernel in [name,"pairedDown"]:
            print(kernel, sum(r[4] for r in rows if r[0]==kernel)/1e6,"ms")
        db.close()


def widths():
    for label in ("v18-mid-widths","v19-mid"):
        s = Path("results",label+".log").read_text(encoding="utf-8-sig")
        for width in [1,2,3,4,6,8]:
            assert f"exact width={width} logits=5959680" in s
            times = re.findall(fr"pass=[0-5] width={width} ms=([0-9.]+)",s)
            assert len(times)==6
            print(label,width,round(statistics.median(map(float,times)),5))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for arg in sys.argv[1:]:
        if arg=="saved":
            check(["v19-"+n for n in ("base","gate","gate2","base2")])
        elif arg=="fixed":
            check([f"v4-{t}-{p}" for t in ("v18-live-width","v19-live-gate") for p in "ab"])
        elif arg=="agent":
            check(["agent18-width","agent19-gate"],True)
        elif arg=="trace":
            traces()
        elif arg=="widths":
            widths()
        else:
            raise ValueError(arg)
