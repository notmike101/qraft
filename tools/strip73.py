"""Equal-work comparison of three four-chunk and two six-chunk grouped dispatches."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read
from zip60 import COUNTERS

BINARY = "e155e9f33d6e8d9a9266f1707439c261e51c9e7083aa4d6284d4248f26752fe7"
ENGINE = "80d252af6ba78339233c39ec0cbec03e1d433443fc804b8561199702c9b73083"
SEEDS = (73,74)
LAYERS = (2,7,16,23,24,25,32,39)
STARTS = (0,68864,130816,174336,189184,-1,-2,-3,-4,-5)


def save(name, rows):
    with (B/f"v73-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def identity(path,binary=BINARY):
    meta = json.loads(path.with_suffix(".hash").read_bytes())
    assert digest(Path(meta["Path"]).read_bytes())==meta["Hash"].lower()==binary


def samples():
    trace = next(r for r in read(B/"v71-checks.csv") if r["item"]=="routes")
    assert digest(Path("results/v64-route.bin").read_bytes())==trace["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v73-strip-{seed}")
        identity(base)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summarize(data):
    stream = iter(data)
    for seed in SEEDS:
        for layer in LAYERS:
            bits = 4 if layer<24 else 5
            fmt = 5 if layer<8 else 6
            for start in STARTS:
                times = defaultdict(list)
                for step in range(10) if start>=0 else [-1]:
                    for j in range(2):
                        row = next(stream)
                        parts = 4 if (step+seed+j)%2 else 6
                        if step<0:
                            parts = 4+2*j
                        assert [int(row[k]) for k in ("seed","layer","gate","down","start","exact",
                                                      "pass","parts","order")]==[
                            seed,layer,bits,fmt,start,3072*8*2048,step,parts,j]
                        ms = float(row["strip_ms"])
                        if step<0:
                            assert ms==0
                        else:
                            assert 0<ms<1000
                            times[(step+seed)%2,parts].append(ms)
                if start>=0:
                    for order in (0,1):
                        four,six = (times[order,b] for b in (4,6))
                        assert len(four)==len(six)==5
                        yield dict(seed=seed,layer=layer,gate=bits,down=fmt,start=start,first=4 if order else 6,
                                   four_ms=median(four),six_ms=median(six),
                                   change_pct=round(100*(median(six)/median(four)-1),6))
    assert next(stream,None) is None


def launches():
    for parts in (4,6):
        for window in range(12//parts):
            stages = ["distribute","scheduleTails","compact","stageGate"]
            if parts==4:
                stages += ["stageGate","panelProjection","panelProjection"]
            else:
                stages += ["panelProjection","panelProjection","stageGate"]
            for i,key in enumerate(stages+["panelProjection","matrixExpert","matrixExpert"]):
                yield parts,window,i,key


def counters(version=73,binary=BINARY):
    for bits in (4,5):
        base = Path(f"profiles/v{version}-strip-{bits}")
        identity(base,binary)
        assert json.loads(base.with_suffix(".args").read_bytes())==["73",str(bits)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for (parts,window,i,name),r in zip(launches(),rows,strict=True):
            assert name in r["Kernel Name"] and r["CC"]=="8.6",r["Kernel Name"]
            yield dict(gate=bits,parts=parts,window=window,index=i,kernel=name,
                       grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in COUNTERS.items()})


def projections():
    from basalt70 import functions, instructions
    for kind,name in (("engine","spec150"),("probe","group_span")):
        path = Path("build/group73",name+".exe")
        sha = digest(path.read_bytes())
        assert sha==(BINARY if kind=="probe" else ENGINE)
        selected = [k for k in functions(path) if "fusion_window" in k]
        for symbol,(size,code) in sorted(instructions(path,selected).items()):
            assert ("Li1024E" in symbol) != ("Li1536E" in symbol)
            yield dict(kind=kind,parts=4 if "Li1024E" in symbol else 6,symbol=symbol,
                       instructions=size,sha256=code)


def same_code(rows):
    from collections import Counter
    def codes(kind,parts):
        return Counter((int(r["instructions"]),r["sha256"]) for r in rows
                       if r["kind"]==kind and int(r["parts"])==parts)
    reference = Counter((int(r["live_inst"]),r["live_sha256"])
                        for r in read(B/"v71-instructions.csv") if r["group"]=="fusion")
    assert len(rows)==21 and len(codes("probe",6))==len(reference)==7
    assert codes("engine",4)==codes("probe",4)==reference


def check():
    same_code(read(B/"v73-projections.csv"))
    paired = list(summarize(read(B/"v73-strip.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in paired]==read(B/"v73-strip-summary.csv")
    profiles = read(B/"v73-compute.csv")
    it = iter(profiles)
    for bits in (4,5):
        for parts,window,i,name in launches():
            row = next(it)
            assert [int(row[k]) for k in ("gate","parts","window","index")]==[bits,parts,window,i]
            assert row["kernel"]==name and int(row["elapsed_ns"])>0
            if i==3:
                assert row["grid"]==f"(8, {2*(256*parts+96)}, 1)"
            if i==7:
                assert row["grid"]=="(32, 256, 1)"
            if i==0:
                assert row["grid"]==f"({8*parts}, 1, 1)"
        for first in (0,4,6):
            group = [r for r in paired if r["gate"]==bits and first in (0,r["first"])]
            changes = [r["change_pct"] for r in group]
            print("Q",bits,"first",first,"n/wins/range/median",len(group),sum(v<0 for v in changes),
                  min(changes),max(changes),median(changes))
        for parts in (4,6):
            group = [r for r in profiles if int(r["gate"])==bits and int(r["parts"])==parts]
            print(parts,"summed ms, MB read/write, instructions M, local sectors",
                  *(round(sum(int(r[k]) for r in group)/scale,4) for k,scale in
                    (("elapsed_ns",1e6),("dram_read",1e6),("dram_write",1e6),("inst",1e6),("local_ld",1))))
    assert next(it,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("projections",list(projections()))
        data = list(samples())
        save("strip",data)
        save("strip-summary",list(summarize(data)))
        save("compute",list(counters()))
    else:
        assert len(sys.argv)==1
    check()
