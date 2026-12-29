"""Equal 10,240-position strips, comparing eight and ten chunks on SM 86."""
from pathlib import Path
from statistics import median
import sys

from isa103 import compare
from opening58 import B, digest, read
from order92 import FIELDS
from reuse97 import raw
from strip73 import identity
import strip146
from tiles94 import save

EXE = Path("build/ten153/ten_window.exe")
BINARY = "8ad03b17197466603c6425cdf75488e700bfe5829d5872617193958f925ceaa6"
SEEDS = (153,154)
STARTS = (0,67584,130816,172032,181248,-1,-2,-3,-4,-5,-6)


def summary(rows):
    return strip146.summary(rows,seeds=SEEDS,starts=STARTS,arms=(8,10),positions=10240,
                            fields=("eight_ms","ten_ms"))


def samples():
    route, = (r for r in read(B/"v147-checks.csv") if r["item"]=="routes")
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v153-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes()
        yield from read(base.with_suffix(".csv"))


def launches(bits):
    ref = [r for r in strip146.launches(bits) if r["arm"]==8 and r["window"]==0]
    for arm in (8,10):
        for window in range(40//arm):
            for r in ref:
                row = dict(r,arm=arm,window=window)
                if arm==10:
                    row["kernel"] = row["kernel"].replace("2048","2560").replace("eight_window","ten_window")
                    grids = {0:(80,1,1),3:(8,5312,1),4:(64,664,1),9:(128,1328,1)}
                    if r["index"] in grids:
                        row["grid"] = str(grids[r["index"]])
                yield row


def counters():
    for bits,layer in ((4,2),(5,25)):
        log = Path(f"results/v153-memcheck-{bits}.log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in (8,10):
            assert f"153,{layer},{bits},{bits+1},130816,167772160,-1,{arm},{arm},0.000000" in log
        base = Path(f"profiles/v153-strip-{bits}")
        data = raw(EXE,BINARY,base,["153",str(bits)])
        for ref,r in zip(launches(bits),data,strict=True):
            assert all(ref[k]==r[k] for k in ("kernel","grid","block")),(ref,r)
            yield dict(**ref,**{k:r[k] for k in FIELDS})


def check():
    code = read(B/"v153-instructions.csv")
    reference = {r["symbol"]:r for r in read(B/"v147-instructions.csv")}
    assert len({r["symbol"] for r in code})==len(code)
    shared = [r for r in code if r["symbol"] in reference]
    assert all(reference[r["symbol"]]==r for r in shared)
    assert all("RouteGroupsILi2560E" in r["symbol"] for r in code if r["symbol"] not in reference)
    assert len(shared)==517 and len(code)-len(shared)==19
    print(len(shared),"identical kernels and 19 new capacity specializations")
    stats = list(summary(read(B/"v153-strip.csv")))
    assert len(stats)==240
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v153-summary.csv")
    for name in ("all",*SEEDS,(4,5),(4,6),(5,6)):
        group = [r for r in stats if name in ("all",r["seed"],(r["gate"],r["down"]))]
        def changes(first):
            return [r["change_pct"] for r in group if r["first"]==first]
        c = changes(0)
        print(name,"faster/total",sum(x<0 for x in c),len(c),"min/median/max %, 8/10 first",
              *(round(x,4) for x in (min(c),median(c),max(c),median(changes(8)),median(changes(10)))))
    counts = read(B/"v153-compute.csv")
    assert len(counts)==216
    for bits in (4,5):
        rows = [r for r in counts if int(r["gate"])==bits]
        for ref,row in zip(launches(bits),rows,strict=True):
            assert all(str(v)==row[k] for k,v in ref.items())
        for arm in (8,10):
            group = [r for r in rows if int(r["arm"])==arm]
            print(bits,arm,"ns, instructions, global loads, local ld/st, DRAM read",
                  *(sum(int(r[k]) for r in group) for k in
                    ("elapsed_ns","inst","global_ld","local_ld","local_st","dram_read")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires both local strip records.")
    if sys.argv[1:]:
        rows = list(samples())
        stats = list(summary(rows))
        profiles = list(counters())
        save(153,"strip",rows)
        save(153,"summary",stats)
        save(153,"compute",profiles)
        save(153,"instructions",list(compare(EXE,BINARY)))
    check()
