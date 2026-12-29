"""Verify 32-route gate panel trials across both formats and orders."""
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

EXE = Path("build/stage91/stage_quads.exe")
BINARY = "85c0338d1965de71a1d17851cab50f6cc1cdbf4a6366c75269128c58e4ba02c9"
SEEDS = (91,92)
SHAPES = ((128,0,0),(128,2,2),(128,4,2),(256,4,2),(256,4,3))
FIELDS = dict(METRICS,barrier_pct="smsp__warp_issue_stalled_barrier_per_warp_active.pct",
              bank_conflicts="l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
              shared_loads="l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
              local_st="l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum")


def save(name,rows):
    with (B/f"v91-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def samples():
    route, = [r for r in read(B/"v89-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v91-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def launches():
    for arm,(threads,steps,buffers) in enumerate(SHAPES):
        for window in (0,1):
            order = ["distribute","scheduleTails","group","stageGate","stagedGate" if arm else "gateGrid",
                     "gateGrid","panelProjection","stageGate","panelProjection","project","project","matrixExpert"]
            for i,name in enumerate(order):
                yield arm,window,i,name,threads,steps,buffers


def counters():
    for bits in (4,5):
        base = Path(f"profiles/v91-strip-{bits}")
        identity(base,BINARY)
        assert json.loads(base.with_suffix(".args").read_bytes())==["91",str(bits)]
        assert "ERROR SUMMARY: 0 errors" in Path(f"results/v91-memcheck-{bits}.log").read_text()
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for (arm,window,i,name,threads,steps,buffers),r in zip(launches(),rows,strict=True):
            assert name in r["Kernel Name"] and r["CC"]=="8.6" and r["Process Name"]==EXE.name
            if arm and i==4:
                assert f"stagedGate<{bits+8}, {threads}, {steps}, {buffers}>" in r["Kernel Name"]
            yield dict(gate=bits,arm=arm,window=window,index=i,kernel=name,
                       grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in FIELDS.items()})


def reference():
    return {r["symbol"]:r["sha256"] for r in read(B/"v89-instructions.csv")
            if "RouteGroupsILi1536E" in r["symbol"]}


def compare():
    assert digest(EXE.read_bytes())==BINARY
    names = sorted(n for n in functions(EXE) if "RouteGroupsILi1536E" in n)
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def check():
    coverage()
    stats = list(summary(read(B/"v91-strip.csv"),SEEDS,len(SHAPES),(*STARTS,-6)))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v91-summary.csv")
    report(stats,len(SHAPES))
    for gate in (4,5):
        for arm in range(1,len(SHAPES)):
            group = [r for r in stats if r["gate"]==gate and r["arm"]==arm]
            print(gate,arm,len(group),"wins",sum(r["change_pct"]<0 for r in group),
                  "median",round(median(r["change_pct"] for r in group),3),"by order",
                  *(round(median(r["change_pct"] for r in group if r["reverse"]==j),3) for j in (0,1)))
    rows = iter(read(B/"v91-compute.csv"))
    for bits in (4,5):
        for arm,window,i,name,threads,steps,buffers in launches():
            r = next(rows)
            assert (bits,arm,window,i,name)==(int(r["gate"]),int(r["arm"]),int(r["window"]),int(r["index"]),r["kernel"])
            assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
            if i==4:
                assert r["grid"]==str((8192//threads,408,1)) and r["block"]==str((threads,1,1))
                if arm:
                    assert int(r["shared_loads"])>0
    assert next(rows,None) is None
    prior = reference()
    assert len(prior)==25
    pending = {f"stagedGateILi{t}ELi{a}ELi{b}ELi{c}E" for t in (12,13) for a,b,c in SHAPES[1:]}
    for r in read(B/"v91-instructions.csv"):
        key = r["symbol"]
        assert int(r["count"])>0 and len(r["sha256"])==64
        if key in prior:
            assert prior.pop(key)==r["sha256"]
        else:
            found, = [tag for tag in pending if tag in key]
            pending.remove(found)
    assert not pending and not prior


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(samples())
        save("strip",data)
        save("summary",list(summary(data,SEEDS,len(SHAPES),(*STARTS,-6))))
        save("compute",list(counters()))
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
