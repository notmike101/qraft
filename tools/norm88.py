"""Audit the full residual mixer, including normalization, both Q8 products and mix."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from counters78 import METRICS
from opening58 import B, digest, read
from strip73 import identity

EXE = Path("build/norm88/packed_norm.exe")
BINARY = "6752e3c1f427e99fb503455e22ddbd8c6f7c897419f745e10f8459acd4620ea5"
SEEDS = range(88,92)
PREFIX = ("_Z4normP","_Z8activateP","_Z3mixP","_Z12zipPositionsILi4ELi8192E",
          "_Z12zipPositionsILi4ELi256E","_Z12zippedPromptILi8192E","_Z12zippedPromptILi256E")


def save(name,rows):
    with (B/f"v88-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        w = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def samples():
    for seed in SEEDS:
        base = Path(f"results/v88-norm-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def paired(data):
    it = iter(data)
    for seed in SEEDS:
        for batch in (256,240):
            times = defaultdict(list)
            for p in range(20):
                reverse = (p+seed)%2
                for j in range(4):
                    arm = 3-j if reverse else j
                    r = next(it)
                    assert [int(r[k]) for k in ("seed","batch","pass","arm","order","exact")]==[
                        seed,batch,p,arm,j,batch*(8192*2+260+2048)]
                    assert 0<float(r["ms"])<100
                    times[reverse,arm].append(float(r["ms"]))
            for arm in (1,2,3):
                for order in (0,1):
                    assert len(times[order,arm])==len(times[order,0])==10
                    a,b = median(times[order,0]),median(times[order,arm])
                    yield dict(seed=seed,batch=batch,arm=arm,reverse=order,control_ms=a,test_ms=b,
                               change_pct=round(100*(b/a-1),6))
    assert next(it,None) is None


def launches():
    for arm in range(4):
        names = ["normalize"] if arm else ["norm","zipPositions"]
        names += ["zippedPrompt"]
        names += ["activatePositions"] if arm==3 else ["activate","zipPositions"]
        names += ["zippedPrompt","combine" if arm>=2 else "mix"]
        for index,name in enumerate(names):
            yield arm,index,name


def counters():
    base = Path("profiles/v88-norm")
    identity(base,BINARY)
    assert json.loads(base.with_suffix(".args").read_bytes())==["88","profile"]
    units,*data = read(Path(str(base)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in data})==1
    for (arm,index,name),r in zip(launches(),data,strict=True):
        assert name in r["Kernel Name"] and r["CC"]=="8.6",r["Kernel Name"]
        yield dict(arm=arm,index=index,kernel=name,grid=r["Grid Size"],block=r["Block Size"],
                   **{k:r[v].replace(",","") for k,v in METRICS.items()})


def compare():
    assert digest(EXE.read_bytes())==BINARY
    names = sorted(n for n in functions(EXE) if n.startswith(PREFIX) or "packed_norm" in n)
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def check():
    stats = list(paired(read(B/"v88-norm.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v88-summary.csv")
    for b in (256,240):
        for arm in (1,2,3):
            rows = [r for r in stats if r["batch"]==b and r["arm"]==arm]
            pct = [r["change_pct"] for r in rows]
            print(b,arm,"wins",sum(p<0 for p in pct),"of",len(pct),"min/median/max",
                  *(round(f(pct),3) for f in (min,median,max)),"orders",
                  *(round(median(r["change_pct"] for r in rows if r["reverse"]==j),3) for j in (0,1)))
    for (arm,index,name),r in zip(launches(),read(B/"v88-compute.csv"),strict=True):
        assert (arm,index,name)==(int(r["arm"]),int(r["index"]),r["kernel"])
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
        if name=="zippedPrompt":
            assert r["grid"]==("(1, 32, 17)" if index<=2 else "(4, 16, 128)")
    ref = {r["symbol"]:r["sha256"] for r in read(B/"v85-instructions.csv") if r["symbol"].startswith(PREFIX)}
    records = read(B/"v88-instructions.csv")
    assert len(records)==len({r["symbol"] for r in records})==len(ref)+4==11
    for r in records:
        assert int(r["count"])>0 and len(r["sha256"])==64
        if "packed_norm" not in r["symbol"]:
            assert ref.pop(r["symbol"])==r["sha256"],r["symbol"]
    assert not ref


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(samples())
        save("norm",data)
        save("summary",list(paired(data)))
        save("compute",list(counters()))
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
