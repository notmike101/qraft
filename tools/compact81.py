"""Compare the same six-chunk routed strip with and without compact down lists."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from counters78 import METRICS
from opening58 import B, digest, read
from strip73 import identity, LAYERS, STARTS

EXE = Path("build/compact81/compact_down.exe")
BINARY = "ddbeba4a3c5c56be4c2aae070c4ebfae93e43f1eaf836729f098cd7918eec195"
SEEDS = (81,82)


def save(name,rows):
    with (B/f"v81-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def samples():
    route, = [r for r in read(B/"v78-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v81-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summary(rows,seeds=SEEDS,arms=4,starts=STARTS):
    data = iter(rows)
    for seed in seeds:
        for layer in LAYERS:
            gate = 4 if layer<24 else 5
            down = 5 if layer<8 else 6
            for start in starts:
                times = defaultdict(list)
                for p in range(10) if start>=0 else [-1]:
                    reverse = (p+seed)%2 if p>=0 else 0
                    for j in range(arms):
                        arm = arms-1-j if reverse else j
                        r = next(data)
                        assert [int(r[k]) for k in ("seed","layer","gate","down","start","exact",
                                                    "pass","arm","order")]==[
                            seed,layer,gate,down,start,3072*8*2048,p,arm,j]
                        ms = float(r["strip_ms"])
                        if start<0:
                            assert ms==0
                        else:
                            assert 0<ms<1000
                            times[reverse,arm].append(ms)
                if start>=0:
                    for order in (0,1):
                        for arm in range(1,arms):
                            before,after = (times[order,i] for i in (0,arm))
                            assert len(before)==len(after)==5
                            u,v = median(before),median(after)
                            yield dict(seed=seed,layer=layer,gate=gate,down=down,start=start,reverse=order,
                                       arm=arm,control_ms=u,test_ms=v,change_pct=round(100*(v/u-1),6))
    assert next(data,None) is None


def report(stats,arms=4):
    for gate,down in ((4,5),(4,6),(5,6)):
        for arm in range(1,arms):
            rows = [r for r in stats if (r["gate"],r["down"],r["arm"])==(gate,down,arm)]
            pct = [r["change_pct"] for r in rows]
            print(gate,down,arm,"wins",sum(x<0 for x in pct),"/",len(pct),"min/median/max",
                  *(round(f(pct),3) for f in (min,median,max)),"by order",
                  *(round(median(r["change_pct"] for r in rows if r["reverse"]==j),3) for j in (0,1)))

def launches():
    for arm in range(4):
        for window in (0,1):
            gate = ["distribute","scheduleTails","compact","stageGate","panelProjection",
                    "panelProjection","stageGate","panelProjection"]
            down = ["project","project","matrixExpert"] if arm else ["matrixExpert","matrixExpert"]
            for i,key in enumerate(gate+down):
                yield arm,window,i,key


def counters():
    for bits in (4,5):
        base = Path(f"profiles/v81-strip-{bits}")
        identity(base,BINARY)
        assert json.loads(base.with_suffix(".args").read_bytes())==["81",str(bits)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for (arm,window,i,name),r in zip(launches(),rows,strict=True):
            assert name in r["Kernel Name"] and r["CC"]=="8.6",r["Kernel Name"]
            yield dict(gate=bits,arm=arm,window=window,index=i,kernel=name,
                       grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in METRICS.items()})


def prior():
    return {r["symbol"]:r["actual"] for r in read(B/"v78-instructions.csv") if "RouteGroupsILi1536E" in r["symbol"]}


def compare():
    assert digest(EXE.read_bytes())==BINARY
    old = prior()
    names = sorted(n for n in functions(EXE) if n in old or "compact_down" in n)
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha,control=old.get(name,""))


def check():
    stats = list(summary(read(B/"v81-strip.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v81-summary.csv")
    report(stats)
    rows = iter(read(B/"v81-compute.csv"))
    for bits in (4,5):
        for arm,window,i,name in launches():
            r = next(rows)
            assert [int(r[k]) for k in ("gate","arm","window","index")]==[bits,arm,window,i]
            assert r["kernel"]==name and int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
            if name=="project":
                grid = (128 if arm<3 else 256,816,1) if i==8 else (64 if bits==4 else 128,256,1)
                assert r["grid"]==str(grid)
    assert next(rows,None) is None
    archive = prior()
    records = read(B/"v81-instructions.csv")
    assert len(records)==len({r["symbol"] for r in records})==len(archive)+8
    for r in records:
        assert int(r["count"])>0 and len(r["sha256"])==64
        if r["control"]:
            assert archive.pop(r["symbol"])==r["control"]==r["sha256"],r["symbol"]
        else:
            assert "compact_down" in r["symbol"]
    assert not archive


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(samples())
        save("strip",data)
        save("summary",list(summary(data)))
        save("compute",list(counters()))
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
