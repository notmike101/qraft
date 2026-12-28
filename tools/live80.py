"""Reproduce large Q8 tile measurements from the v80 register lifetime screen."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from counters78 import METRICS
from opening58 import B, digest, read
from zip60 import SHAPES

BINARY = "2ff7fdfea79c27793eba8d196a26ea6e8edb087abcf436cb3bb841e48fbda0e9"
EXE = Path("build/live80/prompt_live.exe")
SEEDS = range(80,84)
# Active float4s, simultaneous weight rows, K unroll, minimum blocks.
LAYOUTS = [(4,1,4,3),(1,1,4,3),(1,2,4,3),(1,4,4,3),(2,1,4,3),(2,2,4,3),
           (2,4,4,3),(4,2,4,3),(1,2,2,3),(1,2,2,4),(2,2,4,4)]


def save(name,rows):
    with (B/f"v80-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(base):
    sha = json.loads(base.with_suffix(".hash").read_bytes())
    assert sha["Hash"].lower()==digest(Path(sha["Path"]).read_bytes())==BINARY


def samples():
    for seed in SEEDS:
        base = Path(f"results/v80-live-{seed}")
        verify(base)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summary(rows):
    data = iter(rows)
    bins = defaultdict(list)
    for seed in SEEDS:
        for batch in (256,240):
            for key,(name,n,m) in SHAPES.items():
                for p in range(10):
                    order = (seed+p)%2
                    for j in range(len(LAYOUTS)):
                        arm = len(LAYOUTS)-1-j if order else j
                        r = next(data)
                        assert r["key"]==key
                        assert [int(r[k]) for k in ("n","m","batch","seed","pass","arm","exact")]==[
                            n,m,batch,seed,p,arm,batch*m]
                        assert 0<float(r["us"])<1e6
                        bins[name,batch,seed,order,arm].append(float(r["us"]))
    assert next(data,None) is None
    for name,n,m in SHAPES.values():
        for batch in (256,240):
            for arm,(v,r,u,b) in enumerate(LAYOUTS[1:],1):
                changes = []
                for seed in SEEDS:
                    for order in (0,1):
                        control,test = (bins[name,batch,seed,order,a] for a in (0,arm))
                        assert len(control)==len(test)==5
                        changes.append(100*(median(test)/median(control)-1))
                yield dict(projection=name,batch=batch,arm=arm,vectors=v,rows=r,unroll=u,blocks=b,
                           wins=sum(x<0 for x in changes),median_pct=round(median(changes),4),
                           forward_pct=round(median(changes[::2]),4),reverse_pct=round(median(changes[1::2]),4),
                           low_pct=round(min(changes),4),high_pct=round(max(changes),4))


def probes():
    for i,key in enumerate(SHAPES):
        for arm in range(1 if i==0 else 10,11):
            yield i,key,arm


def counters():
    for i,key,arm in probes():
        base = Path(f"profiles/v80-live-{i}-{arm}")
        verify(base)
        assert json.loads(base.with_suffix(".args").read_bytes())==["80",key,str(arm)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for j,(name,r) in enumerate(zip(("zipPositions","zippedPrompt","zipPositions","product"),rows,strict=True)):
            assert name in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(projection=SHAPES[key][0],pair=arm,arm=arm if j>=2 else 0,kernel=name,
                       grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in METRICS.items()})


def verify_counters():
    data = iter(read(B/"v80-compute.csv"))
    for _,key,pair in probes():
        label,n,m = SHAPES[key]
        for arm in (0,pair):
            for name,grid,block in (("zipPositions",(n//256,64,1),256),
                                    ("product" if arm else "zippedPrompt",(4,16,m//64),128)):
                r = next(data)
                assert (r["projection"],int(r["pair"]),int(r["arm"]),r["kernel"])==(label,pair,arm,name)
                assert r["grid"]==str(grid) and r["block"]==str((block,1,1))
                assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
    assert next(data,None) is None


def controls():
    prefixes = ("_Z12zippedPromptILi2048E","_Z12zippedPromptILi4096E",
                "_Z12zipPositionsILi4ELi2048ELi2048E","_Z12zipPositionsILi4ELi4096ELi4096E")
    return {r["symbol"]:r for r in read(B/"v78-instructions.csv") if r["symbol"].startswith(prefixes)}


def compare():
    assert digest(EXE.read_bytes())==BINARY
    archive = controls()
    names = sorted(n for n in functions(EXE) if n in archive or "prompt_live7product" in n)
    table = instructions(EXE,names)
    for name in names:
        yield dict(symbol=name,count=table[name][0],sha256=table[name][1],
                   reference=archive[name]["actual"] if name in archive else "")


def verify_isa():
    archive = controls()
    rows = read(B/"v80-instructions.csv")
    assert len(archive)==4 and len(rows)==len({r["symbol"] for r in rows})==24
    for r in rows:
        assert len(r["sha256"])==64 and int(r["count"])>0
        if r["reference"]:
            old = archive.pop(r["symbol"])
            assert r["count"]==old["actual_count"] and r["reference"]==old["actual"]==r["sha256"]
        else:
            assert "prompt_live7product" in r["symbol"]
    assert not archive


def check():
    verify_counters()
    verify_isa()
    stats = list(summary(read(B/"v80-live.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v80-summary.csv")
    for name,_,_ in SHAPES.values():
        for batch in (256,240):
            rows = [r for r in stats if r["projection"]==name and r["batch"]==batch]
            print(name,batch,"median % (wins)",*(f"{r['median_pct']:.2f}({r['wins']})" for r in rows))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(samples())
        save("compute",list(counters()))
        save("instructions",list(compare()))
        save("live",data)
        save("summary",list(summary(data)))
    else:
        assert len(sys.argv)==1
    check()
