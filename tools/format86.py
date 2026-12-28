"""Measure type-specific down products on v85's unchanged wider gate."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from compact81 import report, summary
from counters78 import METRICS
from opening58 import B, digest, read
from quad83 import coverage
from strip73 import identity, STARTS

EXE = Path("build/format86/format_down.exe")
BINARY = "b375a20155c2b8499479bfa26c425655fa964ec5f877172cf104ce94b3620ac8"
SEEDS = (86,87)


def save(name,rows):
    with (B/f"v86-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def samples():
    route, = [r for r in read(B/"v85-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v86-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def launches(bits):
    for arm in (0,1):
        for window in (0,1):
            order = ["distribute","scheduleTails","group","stageGate","gateGrid","gateGrid",
                     "panelProjection","stageGate","panelProjection"]
            order += ["downGrid","downGrid"] if arm and bits==4 else ["project"]
            order += ["project","matrixExpert"]
            for i,name in enumerate(order):
                yield arm,window,i,name


def counters():
    for bits in (4,5):
        base = Path(f"profiles/v86-strip-{bits}")
        identity(base,BINARY)
        assert json.loads(base.with_suffix(".args").read_bytes())==["86",str(bits)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for (arm,window,i,name),r in zip(launches(bits),rows,strict=True):
            assert name in r["Kernel Name"] and r["CC"]=="8.6",r["Kernel Name"]
            yield dict(gate=bits,arm=arm,window=window,index=i,kernel=name,
                       grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in METRICS.items()})


def prior():
    expected = {}
    for v in (85,81,83):
        for r in read(B/f"v{v}-instructions.csv"):
            symbol = r["symbol"]
            if "RouteGroupsILi1536E" in symbol:
                expected.setdefault(symbol,(v,r["sha256"]))
    return expected


def compare():
    assert digest(EXE.read_bytes())==BINARY
    old = prior()
    names = sorted(n for n in functions(EXE) if "RouteGroupsILi1536E" in n)
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha,source=old[name][0])


def check():
    coverage()
    stats = list(summary(read(B/"v86-strip.csv"),SEEDS,2,(*STARTS,-6)))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v86-summary.csv")
    report(stats,2)
    for d in (5,6):
        for seed in SEEDS:
            group = [r for r in stats if r["seed"]==seed and r["down"]==d]
            print("Q",d,seed,"median by order",*(round(median(r["change_pct"] for r in group
                  if r["reverse"]==j),4) for j in (0,1)))
    rows = iter(read(B/"v86-compute.csv"))
    for bits in (4,5):
        for arm,window,i,name in launches(bits):
            r = next(rows)
            assert [int(r[k]) for k in ("gate","arm","window","index")]==[bits,arm,window,i]
            assert r["kernel"]==name and int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
            if name=="gateGrid":
                assert r["grid"]==str((64,408,1) if i==4 else (64,256,1))
            if name=="downGrid":
                assert r["grid"]==str((128,408,1) if i==9 else (128,256,1))
            if name=="project" and i==9:
                assert r["grid"]==str((128,816,1))
    assert next(rows,None) is None
    archive = prior()
    records = read(B/"v86-instructions.csv")
    for r in records:
        assert int(r["count"])>0 and len(r["sha256"])==64
        assert archive.pop(r["symbol"])==(int(r["source"]),r["sha256"]),r["symbol"]
    assert {v:sum(int(r["source"])==v for r in records) for v in (81,83,85)}=={81:1,83:3,85:24}


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(samples())
        save("strip",data)
        save("summary",list(summary(data,SEEDS,2,(*STARTS,-6))))
        save("compute",list(counters()))
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
