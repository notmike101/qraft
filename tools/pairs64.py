"""Paired checks for both routed products, with all input layout work included."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from opening58 import B, digest, read
from route64 import save
from trials64 import BINARY as NATIVE
from zip60 import COUNTERS

BINARIES = {
    "pairs":"3b1cbbb2ce5096fde97b374c3b35871481a56d49858b261ce4028cb3cbf0d009",
    "down":"1f6bead17ac181dc2d85862c5ccb2b7e152ec4b56b3462cc1179989010b6efe7",
}
CAPTURES = {"pairs":((4,17),(5,26),(4,8),(5,8),(4,23),(5,23)), "down":((5,9),(6,11))}
STARTS = (0,68864,132352,176128,192000,149760)
SEEDS = range(64,68)


def fingerprint(base, family):
    props = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert digest(Path(props["Path"]).read_bytes())==props["Hash"].lower()==BINARIES[family]


def timings(family):
    for seed in SEEDS:
        base = Path(f"results/v64-{family}-{seed}")
        fingerprint(base,family)
        assert not base.with_suffix(".err").read_text(encoding="utf-8-sig").strip()
        rows = read(base.with_suffix(".csv"))
        assert all(int(r["seed"])==seed for r in rows)
        yield from rows


def summary(family,rows):
    gate = family=="pairs"
    arms = range(30 if gate else 13)
    times = defaultdict(list)
    schedules = {}
    it = iter(rows)
    for seed in SEEDS:
        for bits,layer in ((4 if gate else 5,0),(5 if gate else 6,25)):
            for start in STARTS:
                batch = 240 if start==149760 else 256
                for p in range(8):
                    reverse = (seed+p)%2
                    for arm in arms[::-1 if reverse else 1]:
                        r = next(it)
                        assert [int(r[k]) for k in ("seed","layer","bits","start","batch","pass","arm")]==[
                            seed,layer,bits,start,batch,p,arm]
                        shape = tuple(int(r[k]) for k in ("regular","tails","pairs"))
                        assert schedules.setdefault((layer,start),shape)==shape
                        long,short,paired = shape
                        assert 0<paired*2<=long<=batch+96 and 0<short<=256
                        assert long*8+short*4>=batch*8 and 5*long+short<=batch*8
                        assert int(r["exact"])==batch*8*(1024 if gate else 2048)
                        assert 0<float(r["us"])<1e6
                        times[bits,arm,seed,start,reverse].append(float(r["us"]))
    assert next(it,None) is None and all(len(v)==4 for v in times.values())
    for bits in ((4,5) if gate else (5,6)):
        def paired_times(a):
            return [median(times[bits,a,seed,start,d]) for seed in SEEDS for start in STARTS for d in (0,1)]
        base = paired_times(0)
        for a in arms:
            test = paired_times(a)
            gains = [100*(1-y/x) for x,y in zip(base,test,strict=True)]
            yield dict(family=family,bits=bits,arm=a,control_us=round(median(base),4),arm_us=round(median(test),4),
                       median_gain=round(median(gains),4),min_gain=round(min(gains),4),max_gain=round(max(gains),4),
                       wins=sum(v>0 for v in gains),pairs=len(gains))


def kernels(family,bits,arm):
    if family=="pairs":
        yield "control",["routedTile" if bits==4 else "matrixExpert","matrixExpert"]*2
        tail = "routedTile" if arm==26 else "matrixExpert"
        yield "candidate",([] if arm==23 else ["stageGate"])+(["routedTile"]*(1 if arm==8 else 2)+[tail])*2
    else:
        yield "control",["activateDown","matrixExpert","matrixExpert"]
        yield "candidate",["activateDown","downPair","downPair","matrixExpert"]


def profile(family,bits,arm):
    base = Path("profiles",f"v64-{family}-{bits}-{arm}")
    fingerprint(base,family)
    assert json.loads(base.with_suffix(".args").read_bytes())==["64",str(bits),str(arm)]
    units,*rows = read(Path(str(base)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len(set(r["Process ID"] for r in rows))==1
    it = iter(rows)
    for path,names in kernels(family,bits,arm):
        for index,name in enumerate(names):
            r = next(it)
            assert name+"<" in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(family=family,bits=bits,arm=arm,path=path,index=index,kernel=name,
                       grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in COUNTERS.items()})
    assert next(it,None) is None


def assembly(exe,expected):
    assert digest(exe.read_bytes())==expected
    info = subprocess.check_output(["cuobjdump","--dump-resource-usage",exe],text=True)
    names = re.findall(r"Function (_Z10routedTile[^:]+):\s+REG:(\d+) STACK:(\d+)",info)
    selected = {}
    for name,regs,stack in names:
        args = [int(v) for v in re.findall(r"L[ib](\d+)E",name)]
        assert len(args)==9
        bits,rows,blocks,bias,width,zipped,pair,threads,unroll = args
        if width!=16:
            continue
        asm = subprocess.check_output(["cuobjdump","--dump-sass","--function",name,exe],text=True)
        code = re.findall(r"/\*[\da-f]+\*/\s+(.+?)\s*;",asm)
        ops = Counter(op.split()[1 if op.startswith("@") else 0].split(".")[0] for op in code)
        assert ops["FFMA"] and ops["LDG"]
        selected[name] = dict(bits=bits-8,rows=rows,min_blocks=blocks,bias=bias,width=width,staged=zipped,
                              paired=pair,threads=threads,unroll=unroll,registers=int(regs),stack=int(stack),
                              instructions=len(code),ffma=ops["FFMA"],global_load=ops["LDG"],
                              local_load=ops["LDL"],local_store=ops["STL"],
                              sha256=digest("\n".join(code).encode()))
    return selected


def export():
    for family in BINARIES:
        save(family,list(timings(family)))
    save("summary",report())
    save("compute",[row for f,probes in CAPTURES.items() for b,a in probes for row in profile(f,b,a)])
    bench = assembly(Path("build/routes64/route_pairs.exe"),BINARIES["pairs"])
    engine = assembly(Path("build/routes64/spec150.exe"),NATIVE)
    assert len(engine)==2 and all(bench[name]==r for name,r in engine.items())
    save("assembly",[dict(in_engine=int(k in engine),**v) for k,v in sorted(bench.items())])


def report():
    return [r for family in BINARIES for r in summary(family,read(B/f"v64-{family}.csv"))]


def check():
    results = report()
    assert [{k:str(v) for k,v in r.items()} for r in results]==read(B/"v64-summary.csv")
    for family in BINARIES:
        data = read(B/f"v64-{family}.csv")
        print(family,"observations",len(data),"candidate floats on traced inputs",
              sum(int(r["exact"]) for r in data if r["pass"]=="0" and r["arm"]!="0"))
    it = iter(read(B/"v64-compute.csv"))
    for family,probes in CAPTURES.items():
        for bits,arm in probes:
            print(next(r for r in results if (r["family"],r["bits"],r["arm"])==(family,bits,arm)))
            for path,names in kernels(family,bits,arm):
                cost = Counter()
                for index,name in enumerate(names):
                    r = next(it)
                    assert (r["family"],int(r["bits"]),int(r["arm"]),r["path"],int(r["index"]),r["kernel"])==(
                        family,bits,arm,path,index,name)
                    assert all(float(r[k])>=0 for k in COUNTERS)
                    cost.update({k:int(r[k]) for k in ("inst","global_ld","local_ld","dram_read","elapsed_ns")})
                print(path,dict(cost))
    assert next(it,None) is None
    builds = read(B/"v64-assembly.csv")
    live = [r for r in builds if r["in_engine"]=="1"]
    assert sorted((r["bits"],r["unroll"]) for r in live)==[("4","2"),("5","1")]
    for r in builds:
        assert r["width"]=="16" and r["paired"]=="1" and int(r["ffma"])>0
        assert 0<int(r["registers"])<=255 and re.fullmatch("[0-9a-f]{64}",r["sha256"])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export()
    else:
        assert len(sys.argv)==1
    check()
