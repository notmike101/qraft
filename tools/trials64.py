"""Audit same-binary trials of the paired gate and up projections."""
from datetime import datetime
import sys

from opening58 import B, process, read
from route64 import save
import trials62
import trials63

BINARY = "7d07e8e808611708cce4d622555de591e781c5eed03f646e185f359ce24dded8"
RUNS = [
    ("agent64-cache-paired64", True, True),
    ("agent63-cache-base64", True, False),
    ("v64-base64", False, False),
    ("v64-paired64", False, True),
    ("v64-paired64b", False, True),
    ("v64-base64b", False, False),
    ("agent63-cache-base64b", True, False),
    ("agent64-cache-paired64b", True, True),
]


def source(agent):
    return "agent63-cache-q8tiles63" if agent else "v63-q8tiles63"


PAIRS = trials62.Series(64,RUNS,BINARY,trials63.BINARY,source,("--pair-routes",),save,
                        ("--residual-q8","--narrow-q8"))


def validate(name, agent, enabled):
    return trials62.validate(name,agent,enabled,PAIRS)


def attempts():
    start = None
    for label,_,_ in RUNS:
        _,meta = process(label)
        when = datetime.fromisoformat(meta["started"])
        start = start or when
        yield dict(label=label,pid=meta["pid"],start_s=(when-start).total_seconds(),
                   wall_s=round(meta["wall"],6),exit_code=meta["code"])


def check():
    trials62.check(PAIRS)
    rows = read(B/"v64-trials.csv")
    previous = -1
    for item,(name,_,_) in zip(read(B/"v64-attempts.csv"),RUNS,strict=True):
        start,wall = float(item["start_s"]),float(item["wall_s"])
        assert item["label"]==name and start>previous and wall>0 and int(item["exit_code"])==0
        previous = start+wall
        first = next(r for r in rows if r["label"]==name)
        assert first["pid"]==item["pid"] and abs(float(first["process_s"])-wall)<.00001
    for table,fields in [("rounds",("run","width","rounds","accepted")),
                         ("waits",("evaluated","known_rows")),("chunks",("pos",))]:
        old = read(B/f"v63-{table}.csv")
        current = read(B/f"v64-{table}.csv")
        def select(items, label):
            return [tuple(r[k] for k in fields) for r in items if r["label"]==label]
        for name,agent,_ in RUNS:
            assert select(current,name)==select(old,source(agent))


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
