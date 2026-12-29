"""Verify 32-route gate panel trials across both formats and orders."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

from basalt70 import functions, instructions
from counters78 import METRICS
from opening58 import B, digest, read
from quad83 import coverage
from strip73 import identity, LAYERS, STARTS

EXE = Path("build/order92/balanced_gate.exe")
BINARY = "f950a11f63f452015d049c013fc512644efff7aa9d435377de0b0c1e54df9d37"
SEEDS = (92,93)
SHAPES = ((128,0,0),(256,0,0),(256,4,2),(256,0,0))
SQUARE = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
PAIRS = ((0,1),(0,2),(0,3),(1,2),(1,3))
FIELDS = dict(METRICS,barrier_pct="smsp__warp_issue_stalled_barrier_per_warp_active.pct",
              bank_conflicts="l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
              shared_loads="l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
              local_st="l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum")


def save(name,rows):
    with (B/f"v92-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def samples():
    route, = [r for r in read(B/"v89-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v92-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def balanced(rows):
    # Compare all 12 passes together so each arm has three observations in
    # each slot. The separate order split below can expose carryover bias.
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if int(r["pass"])>=0:
            key = tuple(int(r[k]) for k in ("seed","layer","gate","down","start"))
            cells[key][int(r["arm"])].append(r)
    for key,arms in cells.items():
        seed,layer,gate,down,start = key
        for arm in range(4):
            assert sorted(int(r["order"]) for r in arms[arm])==[0]*3+[1]*3+[2]*3+[3]*3
        for a,b in PAIRS:
            def time(arm):
                return median(float(r["strip_ms"]) for r in arms[arm])
            def clock(arm):
                return mean(int(r[k]) for r in arms[arm] for k in ("before_mhz","after_mhz"))
            u,v = time(a),time(b)
            yield dict(seed=seed,layer=layer,gate=gate,down=down,start=start,control=a,arm=b,
                       control_ms=u,test_ms=v,change_pct=round(100*(v/u-1),6),
                       control_mhz=round(clock(a),3),test_mhz=round(clock(b),3))


def summary(rows,seeds=SEEDS):
    data = iter(rows)
    for seed in seeds:
        for layer in LAYERS:
            gate = 4 if layer<24 else 5
            down = 5 if layer<16 else 6
            for start in (*STARTS,-6):
                times = defaultdict(list)
                for p in range(12) if start>=0 else [-1]:
                    index = (p+seed)%4
                    order = SQUARE[3-index if seed%2 else index] if p>=0 else range(4)
                    elapsed = {}
                    for slot,arm in enumerate(order):
                        r = next(data)
                        assert [int(r[k]) for k in ("seed","layer","gate","down","start","exact",
                                                    "pass","arm","order")]==[
                            seed,layer,gate,down,start,3072*8*2048,p,arm,slot]
                        ms = float(r["strip_ms"])
                        clocks = [int(r[k]) for k in ("before_mhz","after_mhz")]
                        if start<0:
                            assert ms==0 and clocks==[0,0]
                        else:
                            assert 0<ms<1000 and min(clocks)>0
                            elapsed[arm] = ms
                    if start>=0:
                        for a,b in PAIRS:
                            reverse = int(order.index(a)>order.index(b))
                            times[a,b,reverse].append((elapsed[a],elapsed[b]))
                for (a,b,reverse),values in times.items():
                    assert len(values)==6
                    u,v = map(median,zip(*values))
                    yield dict(seed=seed,layer=layer,gate=gate,down=down,start=start,reverse=reverse,
                               control=a,arm=b,control_ms=u,test_ms=v,change_pct=round(100*(v/u-1),6))
    assert next(data,None) is None


def launches():
    for arm,(threads,steps,buffers) in enumerate(SHAPES):
        for window in (0,1):
            order = ["distribute","scheduleTails","group","stageGate",
                     ("gateGrid","directGate","stagedGate","directGate")[arm],
                     "gateGrid","panelProjection","stageGate","panelProjection","project","project","matrixExpert"]
            for i,name in enumerate(order):
                yield arm,window,i,name,threads,steps,buffers


def counters():
    for bits in (4,5):
        base = Path(f"profiles/v92-strip-{bits}")
        identity(base,BINARY)
        assert json.loads(base.with_suffix(".args").read_bytes())==["92",str(bits)]
        assert "ERROR SUMMARY: 0 errors" in Path(f"results/v92-memcheck-{bits}.log").read_text()
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for (arm,window,i,name,threads,steps,buffers),r in zip(launches(),rows,strict=True):
            assert name in r["Kernel Name"] and r["CC"]=="8.6" and r["Process Name"]==EXE.name
            if arm in (1,3) and i==4:
                assert f"directGate<{bits+8}, {int(arm==3)}>" in r["Kernel Name"],r["Kernel Name"]
            if arm==2 and i==4:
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
        if "directGate" in name:
            code = subprocess.check_output(["cuobjdump","-sass","-fun",name,EXE],text=True)
            assert ("CCTL.E.PF1" in code)==("ELb1E" in name)
        yield dict(symbol=name,count=count,sha256=sha)


def check():
    coverage()
    data = read(B/"v92-strip.csv")
    stats = list(summary(data))
    overall = list(balanced(data))
    assert [{k:str(v) for k,v in r.items()} for r in overall]==read(B/"v92-balanced.csv")
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v92-summary.csv")
    for gate in (4,5):
        for control,arm in PAIRS:
            def matches(r):
                return (r["gate"],r["control"],r["arm"])==(gate,control,arm)
            group = list(filter(matches,stats))
            cells = list(filter(matches,overall))
            assert len(group)==2*len(cells)==80
            pct = [r["change_pct"] for r in cells]
            print(gate,control,arm,len(cells),"wins",sum(x<0 for x in pct),"min/median/max",
                  *(round(f(pct),3) for f in (min,median,max)),"by order",
                  *(round(median(r["change_pct"] for r in group if r["reverse"]==j),3) for j in (0,1)),
                  "by seed",*(round(median(r["change_pct"] for r in cells if r["seed"]==n),3) for n in SEEDS))
    rows = iter(read(B/"v92-compute.csv"))
    for bits in (4,5):
        for arm,window,i,name,threads,steps,buffers in launches():
            r = next(rows)
            assert (bits,arm,window,i,name)==(int(r["gate"]),int(r["arm"]),int(r["window"]),int(r["index"]),r["kernel"])
            assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
            if i==4:
                assert r["grid"]==str((8192//threads,408,1)) and r["block"]==str((threads,1,1))
                if arm==2:
                    assert int(r["shared_loads"])>0
    assert next(rows,None) is None
    prior = reference()
    assert len(prior)==25
    pending = {f"directGateILi{t}ELb{hint}E" for t in (12,13) for hint in (0,1)}
    for r in read(B/"v91-instructions.csv"):
        if "stagedGate" in r["symbol"] and "ELi256ELi4ELi2E" in r["symbol"]:
            prior[r["symbol"]] = r["sha256"]
    assert len(prior)==27
    for r in read(B/"v92-instructions.csv"):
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
        save("summary",list(summary(data)))
        save("balanced",list(balanced(data)))
        save("compute",list(counters()))
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
