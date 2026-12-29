"""Replay four-tile schedules and validate paired complete-stage measurements."""
import csv
import json
from pathlib import Path
import sys

from basalt70 import functions, instructions
from compact81 import report, summary
from counters78 import METRICS
from opening58 import B, digest, read
from strip73 import identity, STARTS

EXE = Path("build/quad83/quad_routes.exe")
BINARY = "0617dc87e176984e9817b0739f4fe391ad343bf754a46a010c937ffdd1888030"
SEEDS = (83,84)
ARMS = 6


def save(name,rows):
    with (B/f"v83-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def coverage(batch=1536):
    assert batch in (1536,2048,2560)
    # Model one expert at every possible count. The GPU preserves the
    # original index into the concatenated regular list for each tile.
    for n in range(batch+1):
        stops = range(0,8*((n+3)//8),8)
        quads = [j for j in stops if j%32==0 and n-j>=29]
        pairs = [j for j in stops if j%32==0 and 13<=n-j<29]
        singles = [j for j in stops if j%16==0 and n-j<13]
        assert len(pairs)<=1 and len(singles)<=1
        expanded = [j+d for j in quads for d in (0,16)]+pairs
        assert [j+d for j in expanded for d in (0,8)]+singles==list(stops)
        tail = list(range(8*len(stops),n))
        for use_quad in (True,False):
            ranges = [(j,32) for j in quads] if use_quad else []
            ranges += [(j,16) for j in (pairs if use_quad else expanded)]
            ranges += [(j,8) for j in singles]
            actual = [i for j,width in ranges for i in range(j,min(n,j+width))]
            assert len(tail)<=4 and actual+tail==list(range(n))
    # Eight assignments per position, at most three padding slots per expert.
    assert (batch*8+256*3)//32=={1536:408,2048:536,2560:664}[batch]


def samples():
    route, = [r for r in read(B/"v82-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v83-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def paired(rows,seeds=SEEDS):
    return list(summary(rows,seeds,ARMS,(*STARTS,-6)))


def launches():
    for arm in range(ARMS):
        for window in (0,1):
            order = ["distribute","scheduleTails","group" if arm else "compact","stageGate"]
            order += ["gateGrid","gateGrid"] if arm in (2,3) else ["panelProjection"]
            order += ["panelProjection","stageGate","panelProjection"]
            order += ["downGrid","downGrid"] if arm in (4,5) else ["project"]
            order += ["project","matrixExpert"]
            for i,name in enumerate(order):
                yield arm,window,i,name


def counters():
    for bits in (4,5):
        base = Path(f"profiles/v83-strip-{bits}")
        identity(base,BINARY)
        assert json.loads(base.with_suffix(".args").read_bytes())==["83",str(bits)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for (arm,window,i,name),r in zip(launches(),rows,strict=True):
            assert name in r["Kernel Name"] and r["CC"]=="8.6",r["Kernel Name"]
            yield dict(gate=bits,arm=arm,window=window,index=i,kernel=name,
                       grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in METRICS.items()})


def prior():
    return {r["symbol"]:r["sha256"] for r in read(B/"v82-instructions.csv") if "RouteGroupsILi1536E" in r["symbol"]}


def compare():
    assert digest(EXE.read_bytes())==BINARY
    old = prior()
    names = sorted(n for n in functions(EXE) if n in old or "quad_routes" in n)
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha,control=old.get(name,""))


def check():
    coverage()
    stats = paired(read(B/"v83-strip.csv"))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v83-summary.csv")
    report(stats,ARMS)
    rows = iter(read(B/"v83-compute.csv"))
    for bits in (4,5):
        for arm,window,i,name in launches():
            r = next(rows)
            assert [int(r[k]) for k in ("gate","arm","window","index")]==[bits,arm,window,i]
            assert r["kernel"]==name and int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
            if name=="gateGrid":
                assert r["grid"]==str((64 if arm==2 else 128,408,1) if i==4 else (64,256,1))
            if name=="downGrid":
                assert r["grid"]==str((128 if arm==4 else 256,408,1) if i==8 else (128,256,1))
    assert next(rows,None) is None
    archive = prior()
    records = read(B/"v83-instructions.csv")
    assert len(records)==len({r["symbol"] for r in records})==len(archive)+13
    for r in records:
        assert int(r["count"])>0 and len(r["sha256"])==64
        if r["control"]:
            assert archive.pop(r["symbol"])==r["control"]==r["sha256"],r["symbol"]
        else:
            assert "quad_routes" in r["symbol"]
    assert not archive


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(samples())
        save("strip",data)
        save("summary",paired(data))
        save("compute",list(counters()))
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
