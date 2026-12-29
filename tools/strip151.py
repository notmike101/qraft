"""Three-way Q6_K down comparison on identical eight-chunk strips."""
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from isa103 import compare
from opening58 import B, digest, read
from order92 import FIELDS
from quad83 import coverage
from reuse97 import raw
from strip73 import identity
from strip146 import STARTS, launches as previous
from tiles94 import save

EXE = Path("build/quad151/quad_down.exe")
BINARY = "da1662693223af9cc41406644e74773146489ed12d319a555868e06ae01bbc98"
LAYERS = (16,23,24,25,32,39)
ARMS = (0,2,4)
SEEDS = (151,152)


def samples():
    route, = (r for r in read(B/"v147-checks.csv") if r["item"]=="routes")
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v151-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes()
        yield from read(base.with_suffix(".csv"))


def summary(rows,seeds=SEEDS):
    data = iter(rows)
    for seed in seeds:
        for layer in LAYERS:
            gate = 4 if layer<24 else 5
            for start in STARTS:
                values = defaultdict(list)
                permutations = Counter()
                for p in range(12) if start>=0 else [-1]:
                    times = {}
                    k = (p+seed)%6
                    order = tuple(ARMS[(k+(i if k<3 else -i))%3] for i in range(3)) if p>=0 else ARMS
                    permutations[order] += 1
                    for i,arm in enumerate(order):
                        r = next(data)
                        assert [int(r[key]) for key in ("seed","layer","gate","down","start","exact",
                                                       "pass","arm","order")]==[
                            seed,layer,gate,6,start,6144*8*2048,p,arm,i if p>=0 else arm]
                        t = float(r["strip_ms"])
                        assert isfinite(t) and (t>0 if p>=0 else t==0)
                        times[arm] = t
                    if p>=0:
                        for arm in ARMS[1:]:
                            first = 0 if order.index(0)<order.index(arm) else arm
                            values[arm,first].append((times[0],times[arm]))
                if start<0:
                    continue
                assert len(permutations)==6 and set(permutations.values())=={2}
                for arm in ARMS[1:]:
                    assert len(values[arm,0])==len(values[arm,arm])==6
                    for first in (0,arm,-1):
                        subset = values[arm,first] if first>=0 else values[arm,0]+values[arm,arm]
                        a,b = map(median,zip(*subset))
                        yield dict(seed=seed,layer=layer,gate=gate,start=start,rows=arm,first=first,
                                   control_ms=a,test_ms=b,change_pct=100*(b/a-1))
    assert next(data,None) is None


def launches(bits):
    # The gate can be Q4_K or Q5_K. Down is Q6_K throughout this test.
    gate = [r for r in previous(bits) if r["arm"]==8 and r["window"]==0]
    down = [r for r in previous(5) if r["arm"]==8 and r["window"]==0]
    for arm in ARMS:
        main = down[9:10] if arm==0 else [
            dict(kernel=f"void quad_down::wideGrid<{arm}, 32, {3 if arm==2 else 2}>",
                 grid=str((512//arm,536,1)),block="(128, 1, 1)"),
            dict(kernel="void quad_down::wideGrid<4, 16, 3>",grid="(128, 256, 1)",block="(128, 1, 1)")]
        for window in range(3):
            for i,r in enumerate(gate[:9]+main+down[10:]):
                yield dict(gate=bits,arm=arm,window=window,index=i,
                           **{k:r[k] for k in ("kernel","grid","block")})


def counters():
    for bits,layer in ((4,16),(5,25)):
        log = Path(f"results/v151-memcheck-{bits}.log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in ARMS:
            assert f"151,{layer},{bits},6,130816,100663296,-1,{arm},{arm},0.000000" in log
        base = Path(f"profiles/v151-strip-{bits}")
        data = raw(EXE,BINARY,base,["151",str(bits)])
        for ref,r in zip(launches(bits),data,strict=True):
            assert all(ref[k]==r[k] for k in ("kernel","grid","block")),(ref,r)
            yield dict(**ref,**{k:r[k] for k in FIELDS})


def check():
    coverage(2048)
    code = read(B/"v151-instructions.csv")
    reference = {r["symbol"]:r for r in read(B/"v147-instructions.csv")}
    assert len({r["symbol"] for r in code})==len(code)
    shared = [r for r in code if r["symbol"] in reference]
    assert all(reference[r["symbol"]]==r for r in shared)
    assert all("wideGrid" in r["symbol"] for r in code if r["symbol"] not in reference)
    assert len(code)-len(shared)==3
    print(len(shared),"identical kernels and three experimental kernels")
    stats = list(summary(read(B/"v151-strip.csv")))
    assert len(stats)==360
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v151-summary.csv")
    for arm in ARMS[1:]:
        for name in ("all",*SEEDS,4,5):
            group = [r for r in stats if r["rows"]==arm and name in ("all",r["seed"],r["gate"])]
            def changes(first):
                return [r["change_pct"] for r in group if r["first"]==first]
            c = changes(-1)
            print(arm,name,"faster/total",sum(x<0 for x in c),len(c),"min/median/max % and control/test first",
                  *(round(x,4) for x in (min(c),median(c),max(c),median(changes(0)),median(changes(arm)))))
    counts = read(B/"v151-compute.csv")
    assert len(counts)==228
    for bits in (4,5):
        rows = [r for r in counts if int(r["gate"])==bits]
        for ref,row in zip(launches(bits),rows,strict=True):
            assert all(str(v)==row[k] for k,v in ref.items())
        for arm in ARMS:
            group = [r for r in rows if int(r["arm"])==arm and int(r["index"])>=9]
            main = [r for r in group if int(r["index"])==9]
            print(bits,arm,"down: ns, instructions, global loads, local ld/st, DRAM read, main registers and issue %",
                  *(sum(int(r[k]) for r in group) for k in
                    ("elapsed_ns","inst","global_ld","local_ld","local_st","dram_read")),
                  *(median(float(r[k]) for r in main) for k in ("registers","issue_pct")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires the original executable and local records.")
    if sys.argv[1:]:
        samples_raw = list(samples())
        stats = list(summary(samples_raw))
        counters_raw = list(counters())
        save(151,"strip",samples_raw)
        save(151,"summary",stats)
        save(151,"compute",counters_raw)
        save(151,"instructions",list(compare(EXE,BINARY)))
    check()
