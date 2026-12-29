"""Check paired full strips, including the gate and small residual grids."""
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from compact81 import report, summary
import fold_routes
from opening58 import B, digest, read
from order92 import FIELDS
from quad83 import coverage
from strip73 import STARTS, identity
from tiles94 import save

EXE = Path("build/fold109/fold_routes.exe")
BINARY = "d9462f9a29be284d2eef85e5cbf94ef7cd2c547d8604a679d632f4e6009b5885"


def samples(v, binary):
    route, = [r for r in read(B/"v105-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in (v,v+1):
        base = Path(f"results/v{v}-strip-{seed}")
        identity(base,binary)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def kernels(bits,arm):
    gate,down = bits+8,bits+9
    rows = 8 if bits==4 else 4
    mode = int(bits==4)
    return [
        ("void distribute<RouteGroups<1536>>",48,1,256),
        ("void scheduleTails<RouteGroups<1536>>",1,1,256),
        ("quad_routes::group",1,1,32),
        ("void stageGate<1, 0, RouteGroups<1536>>",8,3264,256),
        (f"void quad_routes::gateGrid<{gate}, 4, 32, 2, 1>",64,408,128),
        (f"void quad_routes::gateGrid<{gate}, 4, 16, 3, {1+mode}>",64,256,128),
        (f"void fusion_window::panelProjection<{gate}, {rows}, 8, {16//rows}, 0, 1, 1, 1, RouteGroups<1536>>",256//rows,256,128),
        ("void stageGate<0, 1, RouteGroups<1536>>",8,256,256),
        (f"void fusion_window::panelProjection<{gate}, 8, 4, 4, 0, 1, 1, 0, RouteGroups<1536>>",32,256,128),
        (f"void compact_down::foldedPair<{down}>" if arm else f"void compact_down::project<{down}, 4, 16, 3>",128,816,128),
        (f"void compact_down::project<{down}, {rows}, 8, {4-mode}>",512//rows,256,128),
        (f"void matrixExpert<{down}, 8, {mode}, 4, 1, 1, 1, 0, {3-mode}, 512, {5-3*mode}, 1, RouteGroups<1536>>",64,256,128),
    ]


def launches(bits,design):
    for arm in (0,1):
        for window in (0,1):
            for i,(name,x,y,threads) in enumerate(design(bits,arm)):
                yield dict(gate=bits,arm=arm,window=window,index=i,kernel=name,
                           grid=str((x,y,1)),block=str((threads,1,1)))


def counters(v,exe,binary,design):
    for bits,layer in ((4,2),(5,25)):
        base = Path(f"profiles/v{v}-strip-{bits}")
        identity(base,binary)
        assert json.loads(base.with_suffix(".args").read_bytes())==[str(v),str(bits)]
        log = Path(f"results/v{v}-memcheck-{bits}.log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in (0,1):
            assert f"{v},{layer},{bits},{bits+1},130816,50331648,-1,{arm},{arm},0.000000" in log
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for ref,r in zip(launches(bits,design),rows,strict=True):
            assert r["Process Name"]==exe.name and r["CC"]=="8.6"
            assert ref["kernel"]==r["Kernel Name"].split("(")[0],r["Kernel Name"]
            assert ref["grid"]==r["Grid Size"] and ref["block"]==r["Block Size"]
            yield dict(**ref,**{k:r[name].replace(",","") for k,name in FIELDS.items()})


def compare(exe):
    names = sorted(n for n in functions(exe) if "RouteGroupsILi1536E" in n)
    for name,(count,sha) in sorted(instructions(exe,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def fingerprints(v,drift=None):
    old = {r["symbol"]:r for r in read(B/"v105-instructions.csv") if "RouteGroupsILi1536E" in r["symbol"]}
    rows = read(B/f"v{v}-instructions.csv")
    assert len({r["symbol"] for r in rows})==len(rows)
    common = [r for r in rows if r["symbol"] in old]
    # v110 is an archived failed control. Only the two specific changed
    # hashes from that binary may be recorded as drift.
    changes = {}
    for r in common:
        previous = old[r["symbol"]]
        if previous!=r:
            assert v==110 and "gateGrid" in r["symbol"] and "ELi32E" in r["symbol"]
            assert previous["count"]==r["count"]
            changes[previous["sha256"]] = r["sha256"]
    assert changes==(drift or {})
    if changes:
        print("Invalid v105 control. Preserved",len(changes),"changed gate kernels. Diagnostic timings only.")
    assert len(common)==25
    for d in (13,14):
        assert any(f"compact_down7projectILi{d}ELi4ELi16ELi3E" in r["symbol"] for r in common)
    fresh = [r for r in rows if r["symbol"] not in old]
    assert all(int(r["count"])>0 and len(r["sha256"])==64 for r in fresh)
    return [r["symbol"] for r in fresh]


def check_names(names):
    assert len(names)==2
    for d in (13,14):
        assert any(f"compact_down10foldedPairILi{d}E" in n for n in names)


def analyze(v,design,check_new,drift):
    coverage()
    check_new(fingerprints(v,drift))
    stats = list(summary(read(B/f"v{v}-strip.csv"),(v,v+1),2,(*STARTS,-6)))
    assert [{k:str(x) for k,x in r.items()} for r in stats]==read(B/f"v{v}-summary.csv")
    report(stats,2)
    counters = read(B/f"v{v}-compute.csv")
    expected = (row for bits in (4,5) for row in launches(bits,design))
    for ref,r in zip(expected,counters,strict=True):
        assert all(str(x)==r[k] for k,x in ref.items())
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
    for d in (5,6):
        group = [r for r in stats if r["down"]==d]
        print("Q",d,"wins",sum(r["change_pct"]<0 for r in group),len(group),
              "median %",round(median(r["change_pct"] for r in group),4))
        for seed in (v,v+1):
            print(seed,"by order",*(round(median(r["change_pct"] for r in group
                  if r["seed"]==seed and r["reverse"]==j),4) for j in (0,1)))
        for arm in (0,1):
            subset = [r for r in counters if int(r["gate"])==d-1 and int(r["arm"])==arm]
            main = [r for r in subset if int(r["index"])==9]
            print(arm,"gate/down ms",*(round(sum(int(r["elapsed_ns"]) for r in subset if int(r["index"]) in ids)/1e6,4)
                                    for ids in ((4,5),(9,))),
                  "down inst, regs, local load/store",sum(int(r["inst"]) for r in main),
                  main[0]["registers"],*(sum(int(r[k]) for r in main) for k in ("local_ld","local_st")))


def run(v,exe,binary,design,check_new,drift=None):
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        assert digest(exe.read_bytes())==binary
        data = list(samples(v,binary))
        stats = list(summary(data,(v,v+1),2,(*STARTS,-6)))
        profile = list(counters(v,exe,binary,design))
        code = list(compare(exe))
        for key,rows in (("strip",data),("summary",stats),("compute",profile),("instructions",code)):
            save(v,key,rows)
    else:
        assert len(sys.argv)==1
    analyze(v,design,check_new,drift)


if __name__=="__main__":
    fold_routes.check()
    run(109,EXE,BINARY,kernels,check_names)
