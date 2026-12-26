"""Audit the long routed tiles against v57 with identical short tails."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from statistics import median

from opening58 import B, digest, read, write
from projections58 import METRICS


def parse(line):
    return dict(word.split("=") for word in line.split()[1:])


def export():
    all_rows = []
    sha = None
    for tag in "ab":
        base = Path("results",f"v58-routed-{tag}")
        meta = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
        assert digest(Path(meta["Path"]).read_bytes())==meta["Hash"].lower()
        sha = sha or meta["Hash"]
        assert sha==meta["Hash"]
        count = 0
        for line in base.with_suffix(".log").read_text().splitlines():
            if line.startswith("exact "):
                check = parse(line)
                assert int(check["count"])==int(check["batch"])*8*512
                count += 1
            elif line.startswith("timing "):
                r = parse(line)
                assert all(check[k]==r[k] for k in ("seed","layer","batch","role"))
                all_rows.append(dict(run=tag, **r, exact=check["count"]))
        assert count==8
    write("routed",all_rows)


def counters():
    rows = []
    snapshot = json.loads(Path("results/v58-routed-a.hash").read_text(encoding="utf-8-sig"))
    for bits in (4,5):
        base = Path("profiles", f"v58-q8-routed{bits}")
        meta = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
        assert meta["Hash"]==snapshot["Hash"]
        key,test = json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert int(key)==bits and 1<=int(test)<=5
        units, control, candidate = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns"
        assert control["Kernel Name"].startswith("void matrixExpert<")
        assert candidate["Kernel Name"].startswith("void routedTile<")
        assert control["Process ID"]==candidate["Process ID"]
        assert int(test)==4 and candidate["Kernel Name"].startswith(f"void routedTile<{bits+8}, 8, 2, 0>")
        for arm,row in ((0,control),(test,candidate)):
            assert row["Block Size"]=="(128, 1, 1)" and row["CC"]=="8.6"
            rows.append(dict(bits=bits, arm=arm, grid=row["Grid Size"],
                             **{k:row[v].replace(",","") for k,v in METRICS.items()}))
    write("routed-compute",rows)


def check():
    rows = read(B/"v58-routed.csv")
    data = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    trials = set()
    for row in rows:
        key,tag = row["role"],row["run"]
        seed,batch,step,arm = [int(row[k]) for k in ("seed","batch","pass","arm")]
        assert tag in ("a","b") and (key,int(row["layer"])) in (("up",25),("gate",0))
        assert seed in (22,107) and batch in (240,256) and 0<=arm<6 and 0<=step<8
        assert int(row["exact"])==batch*8*512 and float(row["us"])>0
        trials.add((key,tag,seed,batch,step,arm))
        data[key,batch][arm][tag,seed,step%2].append(float(row["us"]))
    assert len(rows)==len(trials)==2*2*2*2*8*6
    for (key,batch),arms in data.items():
        print(key,batch,"arm, median us, median and worst time reduction %")
        for arm in sorted(arms):
            ratios = [100*(1-median(v)/median(arms[0][idx])) for idx,v in arms[arm].items()]
            print(arm,round(median(median(v) for v in arms[arm].values()),2),round(median(ratios),2),
                  round(min(ratios),2))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("enable assertions and optionally export")
    if sys.argv[1:]:
        export()
        counters()
    check()
    rows = read(B/"v58-routed-compute.csv")
    assert [(int(r["bits"]),int(r["arm"])) for r in rows]==[(4,0),(4,4),(5,0),(5,4)]
    for row in rows:
        assert int(row["local_ld"])==0 and 0<int(row["registers"])<=255
        assert all(float(row[k])>0 for k in METRICS if k!="local_ld")
        assert row["grid"]==("(32, 352, 1)" if row["arm"]=="0" else "(16, 352, 1)")
