"""Audit shorter K loops in the 32-route gate against the production v131 kernels."""
from itertools import accumulate
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys

from live124 import intervals
from opening58 import B, digest, read
from order92 import FIELDS, balanced, summary
from reuse97 import raw
from route109 import compare, kernels
from strip73 import identity
from tiles94 import save

EXE = Path("build/steps139/step_gate.exe")
BINARY = "369157273b7f91d956c83e0952263c3eaf36aeed06f702a32d1c6e9e778b2bc8"
SEEDS = (139,140)
ARMS = ((8,2),(4,2),(2,2),(2,3))


def samples():
    route, = (r for r in read(B/"v131-checks.csv") if r["item"]=="routes")
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v139-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes()
        yield from read(base.with_suffix(".csv"))


def names(code):
    ref = {r["symbol"]:r for r in read(B/"v131-instructions.csv")}
    shared = [r for r in code if r["symbol"] in ref]
    assert len({r["symbol"] for r in code})==len(code)==43
    assert len(shared)==37 and all(ref[r["symbol"]]==r for r in shared)
    result = {}
    for bits in (4,5):
        for arm,(steps,blocks) in enumerate(ARMS):
            tag = (f"shortLoopILi{bits+8}ELi{steps}ELi{blocks}E" if arm else
                   f"gateGridILi{bits+8}ELi4ELi32ELi2ELi1E")
            r, = (r for r in code if tag in r["symbol"])
            assert (r["symbol"] in ref)==(arm==0)
            assert int(r["count"])>0 and re.fullmatch("[0-9a-f]{64}",r["sha256"])
            result[r["symbol"]] = bits,arm
    return result


def lifetimes(symbols):
    asm = subprocess.check_output(["cuobjdump","-sass","-fun",",".join(symbols),EXE],text=True)
    for part in asm.split("Function : ")[1:]:
        bits,arm = symbols[part.split()[0]]
        for r in intervals(part,ARMS[arm][0]):
            yield dict(gate=bits,arm=arm,**r)


def launches(bits):
    for arm,(steps,blocks) in enumerate(ARMS):
        seq = kernels(bits,0)
        if arm:
            seq[4] = f"void step_gate::shortLoop<{bits+8}, {steps}, {blocks}>",64,408,128
        for window in (0,1):
            for i,(name,x,y,threads) in enumerate(seq):
                yield dict(gate=bits,arm=arm,window=window,index=i,kernel=name,
                           grid=str((x,y,1)),block=str((threads,1,1)))


def counters():
    for bits,layer in ((4,2),(5,25)):
        log = Path(f"results/v139-memcheck-{bits}.log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in range(4):
            assert f"139,{layer},{bits},{bits+1},130816,50331648,-1,{arm},{arm},0.000000" in log
        base = Path(f"profiles/v139-strip-{bits}")
        data = raw(EXE,BINARY,base,["139",str(bits)])
        for ref,r in zip(launches(bits),data,strict=True):
            assert all(ref[k]==r[k] for k in ("kernel","grid","block")), (ref,r)
            yield dict(**ref,**{k:r[k] for k in FIELDS})


def report(data,stats,cells):
    for bits in (4,5):
        for arm in (1,2,3):
            def matches(r):
                return (r["gate"],r["control"],r["arm"])==(bits,0,arm)
            group = list(filter(matches,cells))
            by_order = list(filter(matches,stats))
            assert len(by_order)==2*len(group)==80
            pct = [r["change_pct"] for r in group]
            print(bits,arm,"wins",sum(p<0 for p in pct),"min median max",
                  *(round(f(pct),3) for f in (min,median,max)),"order",
                  *(round(median(r["change_pct"] for r in by_order if r["reverse"]==j),3) for j in (0,1)),
                  "seed",*(round(median(r["change_pct"] for r in group if r["seed"]==s),3) for s in SEEDS))
        for arm in range(4):
            obs = [r for r in data if int(r["gate"])==bits and int(r["arm"])==arm and int(r["pass"])>=0]
            ms = sorted(float(r["strip_ms"]) for r in obs)
            assert len(ms)==480
            print(bits,arm,"mean p95 max ms",*(round(v,4) for v in (mean(ms),ms[455],ms[-1])),
                  "mean MHz",round(mean(int(r[k]) for r in obs for k in ("before_mhz","after_mhz")),1))


def check_schedule(data):
    assert len(data)==64*sum(steps for steps,_ in ARMS)
    for bits in (4,5):
        for arm,(steps,_) in enumerate(ARMS):
            rows = [r for r in data if (r["gate"],r["arm"])==(bits,arm)]
            n, = {r["loop"] for r in rows}
            assert len(rows)==32*steps and {(r["offset"],r["component"]) for r in rows}=={
                (p*32768+j*512,c) for p in range(8) for j in range(steps) for c in range(4)}
            delta = [0]*n
            for r in rows:
                assert 0<=r["load"]<r["first"]<r["last"]<n
                delta[r["load"]]+=1
                delta[r["last"]]-=1
            live = list(accumulate(delta))
            assert live[-1]==0 and min(live)>=0
            print(bits,arm,"body instructions, peak/mean live, mean distance until use",n,max(live),
                  round(mean(live),2),round(mean(r["first"]-r["load"] for r in rows),2))


def check_counters(rows):
    for ref,r in zip((r for bits in (4,5) for r in launches(bits)),rows,strict=True):
        assert all(str(v)==str(r[k]) for k,v in ref.items())
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
    for bits in (4,5):
        for arm in range(4):
            grid = [r for r in rows if (int(r["gate"]),int(r["arm"]),int(r["index"]))==(bits,arm,4)]
            print(bits,arm,"main gate us, regs, occupancy, issue, long scoreboard, local ld/st, warp inst",
                  round(sum(float(r["elapsed_ns"]) for r in grid)/1000,3),
                  *(round(mean(float(r[k]) for r in grid),3) for k in
                    ("registers","occupancy_pct","issue_pct","long_scoreboard_pct")),
                  *(sum(int(r[k]) for r in grid) for k in ("local_ld","local_st","inst")))


def check(export):
    if export:
        assert digest(EXE.read_bytes())==BINARY
        code = [{k:str(v) for k,v in r.items()} for r in compare(EXE)]
        live = list(lifetimes(names(code)))
        timings = list(samples())
        results = list(counters())
    else:
        code = read(B/"v139-instructions.csv")
        live = [{k:int(v) for k,v in r.items()} for r in read(B/"v139-lifetimes.csv")]
        timings = read(B/"v139-strip.csv")
        results = read(B/"v139-compute.csv")
    names(code)
    check_schedule(live)
    check_counters(results)
    stats = list(summary(timings,SEEDS))
    cells = list(balanced(timings))
    report(timings,stats,cells)
    if export:
        for tag,rows in (("instructions",code),("lifetimes",live),("strip",timings),("compute",results),
                         ("summary",stats),("balanced",cells)):
            save(139,tag,rows)
    else:
        for tag,rows in (("summary",stats),("balanced",cells)):
            assert [{k:str(v) for k,v in r.items()} for r in rows]==read(B/f"v139-{tag}.csv")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the original binary and private artifacts.")
    check(bool(sys.argv[1:]))
