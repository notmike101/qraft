"""Validate the recurrent microbenchmarks, including carried state at four boundaries."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, read
from session65 import save
from shared65 import COUNTS, SEEDS, verify

BINARY = "20634831d3d266da6b1713e1600acfc7268125ccdd9515ed2dc7ba0596a80fe1"
PROBES = [10, 15]


def samples():
    for seed in SEEDS:
        base = Path(f"results/v65-delta-{seed}")
        verify(base,BINARY)
        assert not base.with_suffix(".err").read_bytes()
        rows = read(base.with_suffix(".csv"))
        assert all(int(r["seed"])==seed for r in rows)
        yield from rows


def metrics():
    for arm in PROBES:
        base = Path(f"profiles/v65-delta-{arm}")
        verify(base,BINARY)
        assert json.loads(base.with_suffix(".args").read_bytes())==["65",str(arm)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for kernel,r in zip(["delta","deltaGroup"],rows,strict=True):
            assert kernel in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(arm=arm,kernel=kernel,grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in COUNTS.items()})


def summarize(rows):
    it = iter(rows)
    times = defaultdict(list)
    for seed in SEEDS:
        for b in (256,240):
            for p in range(8):
                reverse = (seed+p)%2
                for j in range(21):
                    a = 20-j if reverse else j
                    r = next(it)
                    assert [int(r[k]) for k in ("seed","batch","pass","arm","state_floats","output_floats")]==[
                        seed,b,p,a,4096*128*4,4096*b*4]
                    assert 0<float(r["us"])<1e5
                    times[b,a,seed,reverse].append(float(r["us"]))
    assert next(it,None) is None
    for b in (256,240):
        for a in range(1,21):
            old,new = [[median(times[b,i,s,o]) for s in SEEDS for o in (0,1)] for i in (0,a)]
            gains = [100*(1-y/x) for x,y in zip(old,new)]
            yield dict(batch=b,arm=a,baseline_us=round(median(old),5),test_us=round(median(new),5),
                       median_gain=round(median(gains),5),min_gain=round(min(gains),5),
                       max_gain=round(max(gains),5),wins=sum(g>0 for g in gains),pairs=len(gains))


def check(timing=False):
    data = list(summarize(read(B/"v65-delta.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in data]==read(B/"v65-delta-summary.csv")
    for b in (256,240):
        rows = [r for r in data if r["batch"]==b]
        print(b,"median % by arm",*[round(r["median_gain"],2) for r in rows])
        for row in sorted(rows,key=lambda r:-r["median_gain"])[:3]:
            print(row)
    if timing:
        return
    it = iter(read(B/"v65-delta-compute.csv"))
    assert PROBES
    for arm in PROBES:
        for name in ("delta","deltaGroup"):
            r = next(it)
            assert (int(r["arm"]),r["kernel"])==(arm,name)
            assert all(0<=float(r[k]) for k in COUNTS)
            print(arm,name,*(r[k] for k in ("inst","global_ld","l2_read","long_scoreboard_pct",
                                             "local_ld","registers","occupancy_pct")))
    assert next(it,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["timings"],["export"]):
        raise SystemExit("run with assertions enabled")
    if len(sys.argv)>1:
        save("delta",list(samples()))
        save("delta-summary",list(summarize(read(B/"v65-delta.csv"))))
    if sys.argv[1:]==["export"]:
        save("delta-compute",list(metrics()))
    check(sys.argv[1:]==["timings"])
