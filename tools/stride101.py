"""Balanced complete-strip test of bounded grids on the recorded route schedule."""
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from order92 import balanced, summary, reference, FIELDS
import padding101
from reuse97 import raw
from strip73 import identity
from tiles94 import save

EXE = Path("build/stride101/stride_grid.exe")
BINARY = "f8b40b1f883f01ebb36547aca4df550ca020067c970dc0da605dd3f8b4f1db59"
SEEDS = (101,102)


def samples():
    route, = [r for r in read(B/"v99-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v101-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def launches():
    for gate in (4,5):
        for arm in range(4):
            for window in range(2):
                names = ["distribute","scheduleTails","group","stageGate","gateGrid","gateGrid",
                         "panelProjection","stageGate","panelProjection","project","project","matrixExpert"]
                for i,name in enumerate(names):
                    grid = None
                    if i in (4,5,9,10):
                        key = {4:"gate32",5:"gate16",9:"down16",10:"down8"}[i]
                        _,x4,x5,maximum,cap = padding101.GRIDS[key]
                        reduced = arm & (1 if i<6 else 2)
                        if reduced:
                            name = "gateLoop" if i<6 else "downLoop"
                        grid = (x4 if gate==4 else x5,cap if reduced else maximum,1)
                    yield gate,arm,window,i,name,grid


def counters():
    for gate in (4,5):
        base = Path(f"profiles/v101-strip-{gate}")
        assert "ERROR SUMMARY: 0 errors" in Path(f"results/v101-memcheck-{gate}.log").read_text()
        rows = raw(EXE,BINARY,base,["101",str(gate)])
        for (bits,arm,window,i,name,grid),r in zip((a for a in launches() if a[0]==gate),rows,strict=True):
            assert name in r["kernel"],r["kernel"]
            yield dict(gate=gate,arm=arm,window=window,index=i,**r)


def compare():
    assert digest(EXE.read_bytes())==BINARY
    names = sorted(n for n in functions(EXE) if "RouteGroupsILi1536E" in n)
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def check():
    padding101.check()
    data = read(B/"v101-strip.csv")
    stats = list(summary(data,SEEDS))
    cells = list(balanced(data))
    for tag,values in (("summary",stats),("balanced",cells)):
        assert [{k:str(x) for k,x in r.items()} for r in values]==read(B/f"v101-{tag}.csv")
    rows = read(B/"v101-compute.csv")
    for (gate,arm,window,i,name,grid),r in zip(launches(),rows,strict=True):
        assert name in r["kernel"]
        assert [int(r[k]) for k in ("gate","arm","window","index")]==[gate,arm,window,i]
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
        if grid:
            assert r["grid"]==str(grid) and r["block"]=="(128, 1, 1)"
    prior = reference()
    assert len(prior)==25
    pending = {f"gateLoopILi{t}ELi{w}E" for t in (12,13) for w in (16,32)}
    pending.update(f"downLoopILi{t}ELi{8 if w==8 and t==13 else 4}ELi{w}E" for t in (13,14) for w in (8,16))
    for r in read(B/"v101-instructions.csv"):
        key = r["symbol"]
        assert int(r["count"])>0 and len(r["sha256"])==64
        if key in prior:
            assert prior.pop(key)==r["sha256"],key
        else:
            tag, = [k for k in pending if k in key]
            pending.remove(tag)
    assert not pending and not prior
    for gate in (4,5):
        for arm in (1,2,3):
            def matched(r):
                return r["gate"]==gate and r["control"]==0 and r["arm"]==arm
            group = list(filter(matched,cells))
            split = list(filter(matched,stats))
            assert len(split)==2*len(group)==80
            pct = [r["change_pct"] for r in group]
            print(gate,arm,"wins",sum(p<0 for p in pct),"min median max",
                  *(round(f(pct),3) for f in (min,median,max)),"order",
                  *(round(median(r["change_pct"] for r in split if r["reverse"]==j),3) for j in (0,1)),
                  "seed",*(round(median(r["change_pct"] for r in group if r["seed"]==s),3) for s in SEEDS))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(samples())
        save(101,"strip",data)
        save(101,"balanced",list(balanced(data)))
        save(101,"summary",list(summary(data,SEEDS)))
        save(101,"instructions",list(compare()))
        save(101,"compute",list(counters()))
    else:
        assert len(sys.argv)==1
    check()