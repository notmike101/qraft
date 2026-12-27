"""Audit same-binary trials of the two-chunk prompt expert dispatch."""
from datetime import datetime
from pathlib import Path
import json
import sys

from opening58 import B, process, read
from session65 import BINARY, save
import trials62
import trials64

RUNS = [
    ('v65-window65', False, True),
    ('v65-base65', False, False),
    ('agent64-cache-base65', True, False),
    ('agent65-cache-window65', True, True),
    ('agent65-cache-window65b', True, True),
    ('agent64-cache-base65b', True, False),
    ('v65-base65b', False, False),
    ('v65-window65b', False, True),
]


def source(agent):
    return "agent64-cache-paired64" if agent else "v64-paired64"


PAIRS = trials62.Series(65,RUNS,BINARY,trials64.BINARY,source,("--route-window",),save,
                        ("--residual-q8","--narrow-q8","--pair-routes"))


def validate(name, agent, enabled):
    return trials62.validate(name,agent,enabled,PAIRS)


def attempts(series=PAIRS, failed=()):
    entries = [(label,process(label)[1]) for label,_,_ in series.runs]
    for r in failed:
        meta = json.loads(Path("results",r["label"],"identity.json").read_bytes())
        assert meta["code"] and meta["sha256"]==series.binary
        entries.append((r["label"],meta))
    starts = sorted((datetime.fromisoformat(meta["started"]),label,meta) for label,meta in entries)
    start = starts[0][0]
    for when,label,meta in starts:
        yield dict(label=label,pid=meta["pid"],start_s=(when-start).total_seconds(),
                   wall_s=round(meta["wall"],6),exit_code=meta["code"])


def check(series=PAIRS, failed=()):
    trials62.check(series)
    v = series.version
    rows = read(B/f"v{v}-trials.csv")
    previous = -1
    sequence = read(B/f"v{v}-attempts.csv")
    assert [a["label"] for a in sequence if int(a["exit_code"])]==[r["label"] for r in failed]
    assert [a["label"] for a in sequence if not int(a["exit_code"])]==[name for name,_,_ in series.runs]
    assert len({a["label"] for a in sequence})==len(sequence)
    for i,item in enumerate(sequence):
        name = item["label"]
        start,wall = float(item["start_s"]),float(item["wall_s"])
        assert start>previous and wall>0
        previous = start+wall
        if int(item["exit_code"]):
            r = next(r for r in failed if r["label"]==name)
            assert (r["exit_code"],r["pid"])==(item["exit_code"],item["pid"])
            assert abs(float(r["wall_s"])-wall)<.00001
            assert r["repeat"] in {a["label"] for a in sequence[i+1:] if not int(a["exit_code"])}
            continue
        first = next(r for r in rows if r["label"]==name)
        assert first["pid"]==item["pid"] and abs(float(first["process_s"])-wall)<.00001
    for table,fields in [("rounds",("run","width","rounds","accepted")),
                         ("waits",("evaluated","known_rows")),("chunks",("pos",))]:
        old = read(B/f"v{series.previous}-{table}.csv")
        current = read(B/f"v{v}-{table}.csv")
        def select(items, label):
            return [tuple(r[k] for k in fields) for r in items if r["label"]==label]
        for name,agent,enabled in series.runs:
            if table=="chunks" and enabled and series.schedule:
                assert select(current,name)==[(str(end),) for end in series.schedule(agent).ends]
            else:
                assert select(current,name)==select(old,series.source(agent))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("attempts",list(attempts()))
        trials62.export(PAIRS)
    elif len(sys.argv)==2:
        print(validate(*next(run for run in RUNS if run[0]==sys.argv[1]))[0]["prefill_ms"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
