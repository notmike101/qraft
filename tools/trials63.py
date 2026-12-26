"""Paired same-binary trials of grouped prompt and single-position Q8 projections."""
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

from opening58 import B, process, read, signatures
import trials62

BINARY = "d7b88e8219c535cbb710d93fb7e243bdee4efa57681f536bdb56335ab4bf4ebb"
EXCLUDED = [("v63-base63","v63-base63r")]
RUNS = [
    ("agent63-cache-q8tiles63", True, True),
    ("agent62-cache-base63", True, False),
    ("v63-base63r", False, False),
    ("v63-q8tiles63", False, True),
    ("v63-q8tiles63b", False, True),
    ("v63-base63b", False, False),
    ("agent62-cache-base63b", True, False),
    ("agent63-cache-q8tiles63b", True, True),
]


def save(name, rows):
    with (B/f"v63-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def source(agent):
    return "agent62-cache-skip62" if agent else "v62-skip62"


TILES = trials62.Series(63,RUNS,BINARY,trials62.BINARY,source,("--residual-q8","--narrow-q8"),save)


def validate(name, agent, enabled):
    return trials62.validate(name, agent, enabled, TILES)


def attempts():
    """Windows can reuse a PID. Keep the start offset and verify the entire timeline."""
    starts = []
    for label in [r[0] for r in RUNS]+[r[0] for r in EXCLUDED]:
        meta = json.loads((Path("results",label)/"identity.json").read_bytes())
        assert meta["sha256"]==BINARY and "--profile" not in meta["args"]
        starts.append((datetime.fromisoformat(meta["started"]),label,meta))
    first = min(starts)[0]
    for when,label,meta in sorted(starts):
        yield dict(label=label,pid=meta["pid"],start_s=(when-first).total_seconds(),
                   wall_s=round(meta["wall"],6),exit_code=meta["code"])


def failures():
    """Keep the failed start separate from all complete, paired processes."""
    for label,repeat in EXCLUDED:
        path = Path("results",label)
        meta = json.loads((path/"identity.json").read_bytes())
        other,again = process(repeat)
        assert meta["code"]==1 and meta["sha256"]==again["sha256"]==BINARY
        assert meta["args"][1:]==again["args"][1:]
        assert signatures(path,"error ")==["error end headroom"]
        assert signatures(path,"cached=")==["cached=0 evaluated=150000","cached=150000 evaluated=0"]
        assert signatures(path,"generated_ids ")==signatures(other,"generated_ids ")[:1]
        completed, = signatures(path,"run=")
        row = dict(s.split("=") for s in completed.split())
        assert int(row["free"])>=640*2**20 and int(row["seed"])==16
        assert len(signatures(path,"checkpoint=restore pos=150000 "))==1
        gpu = read(path/"gpu.csv")
        ms, = signatures(path,"prefill_ms=")
        start = datetime.fromisoformat(meta["started"])
        assert start+timedelta(seconds=meta["wall"])<datetime.fromisoformat(again["started"])
        yield dict(label=label,repeat=repeat,pid=meta["pid"],binary_sha256=meta["sha256"],
                   exit_code=meta["code"],reason="end headroom",completed_replies=1,
                   last_success_free_mib=int(row["free"])//2**20,failed_free_below_mib=640,
                   peak_device_mib=max(int(list(r.values())[1]) for r in gpu),
                   prefill_ms=ms.split("=")[1],wall_s=round(meta["wall"],5))


def check():
    trials62.check(TILES)
    excluded = read(B/"v63-exclusions.csv")
    assert [(r["label"],r["repeat"]) for r in excluded]==EXCLUDED
    passed = read(B/"v63-trials.csv")
    sequence = read(B/"v63-attempts.csv")
    assert [r["label"] for r in sequence if r["exit_code"]=="0"]==[label for label,_,_ in RUNS]
    assert [r["label"] for r in sequence if r["exit_code"]!="0"]==[r["label"] for r in excluded]
    previous = -1
    for item in sequence:
        start,wall = float(item["start_s"]),float(item["wall_s"])
        assert start>previous and wall>0
        previous = start+wall
        records = excluded if int(item["exit_code"]) else passed
        row = next(r for r in records if r["label"]==item["label"])
        assert item["pid"]==row["pid"] and item["exit_code"]==row.get("exit_code","0")
        assert abs(wall-float(row.get("wall_s",row.get("process_s"))))<.00001
    for row in excluded:
        assert row["reason"]=="end headroom" and row["exit_code"]=="1" and row["binary_sha256"]==BINARY
        assert row["completed_replies"]=="1" and int(row["last_success_free_mib"])>=640
        assert row["failed_free_below_mib"]=="640" and float(row["prefill_ms"])>0
        assert row["label"] not in {r["label"] for r in passed}
        assert row["repeat"] in {r["label"] for r in passed}
        print("Excluded incomplete process",row["label"],row["reason"],"repeat",row["repeat"])
    for table, fields in [
        ("rounds", ("run","width","rounds","accepted")),
        ("waits", ("evaluated","known_rows")),
        ("chunks", ("pos",)),
    ]:
        old = read(B/f"v62-{table}.csv")
        rows = read(B/f"v63-{table}.csv")
        def select(items, label):
            return [tuple(r[k] for k in fields) for r in items if r["label"]==label]
        for name,agent,_ in RUNS:
            assert select(rows,name)==select(old,source(agent))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("attempts",list(attempts()))
        save("exclusions",list(failures()))
        trials62.export(TILES)
    elif len(sys.argv)==2:
        print(validate(*next(run for run in RUNS if run[0]==sys.argv[1]))[0]["prefill_ms"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
