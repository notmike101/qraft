"""Check equal-position FFN timings for two 256-position groups versus one 512-position group."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read
from route64 import save
from zip60 import COUNTERS

BINARY = "aa151059a4a944aee7b3ff52a00a4ffa003bb4dcc7d3394f5e3ec474d2a47f4f"
LAYERS = (0,7,16,23,24,25,32,39)
STARTS = (0,68864,132352,176128,191744)
SEEDS = (64,65)


def fingerprint(base):
    props = json.loads(base.with_suffix(".hash").read_bytes())
    assert digest(Path(props["Path"]).read_bytes())==BINARY==props["Hash"].lower()


def timings():
    for seed in SEEDS:
        base = Path(f"results/v64-window-{seed}")
        fingerprint(base)
        assert not base.with_suffix(".err").read_text(encoding="utf-8-sig").strip()
        rows = read(base.with_suffix(".csv"))
        assert all(int(r["seed"])==seed for r in rows)
        yield from rows


def plan(bits):
    tail = "matrixExpert" if bits==4 else "routedTile"
    tile = ["routedTile","routedTile",tail]*2
    group = ["distribute","scheduleTails","stageGate"]
    yield 256,(group+tile)*2
    yield 512,group+([] if bits==4 else ["stageGate"])+tile


def profile(bits):
    base = Path(f"profiles/v64-window-{bits}")
    fingerprint(base)
    assert json.loads(base.with_suffix(".args").read_bytes())==["64",str(bits)]
    units,*rows = read(Path(str(base)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len(set(r["Process ID"] for r in rows))==1
    it = iter(rows)
    for width,names in plan(bits):
        for i,name in enumerate(names):
            r = next(it)
            assert name in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(bits=bits,width=width,index=i,kernel=name,grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in COUNTERS.items()})
    assert next(it,None) is None


def summary(table):
    times = defaultdict(list)
    it = iter(table)
    for seed in SEEDS:
        for layer in LAYERS:
            for start in STARTS:
                for p in range(12):
                    reverse = (seed+p)%2
                    for arm in (reverse,1-reverse):
                        row = next(it)
                        assert [int(row[k]) for k in ("seed","layer","bits","start","pass","arm","exact")]==[
                            seed,layer,4 if layer<24 else 5,start,p,arm,4194304]
                        assert 0<float(row["us"])<1e6
                        times[layer,seed,start,reverse,arm].append(float(row["us"]))
    assert next(it,None) is None
    for bits in (4,5):
        layers = [layer for layer in LAYERS if (4 if layer<24 else 5)==bits]
        for group in [[k] for k in layers]+[layers]:
            a,b = [[median(times[layer,seed,start,d,arm])
                    for layer in group for seed in SEEDS for start in STARTS for d in (0,1)] for arm in (0,1)]
            gain = [100*(1-y/x) for x,y in zip(a,b,strict=True)]
            yield dict(bits=bits,layer=group[0] if len(group)==1 else "all",two_us=round(median(a),4),
                       one_us=round(median(b),4),median_gain=round(median(gain),4),min_gain=round(min(gain),4),
                       max_gain=round(max(gain),4),wins=sum(g>0 for g in gain),pairs=len(gain))


def check():
    results = list(summary(read(B/"v64-window.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in results]==read(B/"v64-window-summary.csv")
    for r in results:
        print(r)
    it = iter(read(B/"v64-window-compute.csv"))
    for bits in (4,5):
        for width,names in plan(bits):
            rows = []
            for i,name in enumerate(names):
                r = next(it)
                assert (int(r["bits"]),int(r["width"]),int(r["index"]),r["kernel"])==(bits,width,i,name)
                assert all(float(r[k])>=0 for k in COUNTERS)
                rows.append(r)
            print(bits,width,{k:sum(int(r[k]) for r in rows) for k in
                              ("inst","dram_read","dram_write","local_ld","elapsed_ns")})
    assert next(it,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("window",list(timings()))
        save("window-summary",list(summary(read(B/"v64-window.csv"))))
        save("window-compute",list(profile(4))+list(profile(5)))
    else:
        assert len(sys.argv)==1
    check()
