"""Check complete sparse attention splits with eight heads per block."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, read
from session66 import save
from shared65 import COUNTS, verify

BINARY = "bde47a4639c692f4e55672f589a4acbb9976900caf17c1f12f8c5ff96391403c"
SEEDS = range(66,70)
BATCH = (256,240,1,2,4,8)
PROBES = [(256,6),(256,10),(2,10)]


def samples():
    for seed in SEEDS:
        base = Path(f"results/v66-heads-{seed}")
        verify(base,BINARY)
        assert not base.with_suffix(".err").read_bytes()
        rows = read(base.with_suffix(".csv"))
        assert all(int(r["seed"])==seed for r in rows)
        yield from rows


def metrics():
    for b,arm in PROBES:
        base = Path(f"profiles/v66-heads-{b}-{arm}")
        verify(base,BINARY)
        assert json.loads(base.with_suffix(".args").read_bytes())==["66",str(b),str(arm)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for kernel,r in zip(["attendTile","eightSplit"],rows,strict=True):
            assert kernel in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(batch=b,arm=arm,kernel=kernel,grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in COUNTS.items()})


def summarize(rows):
    it = iter(rows)
    times = defaultdict(list)
    for seed in SEEDS:
        for b in BATCH:
            for cluster in (0,1):
                for p in range(8):
                    rev = (seed+p)%2
                    for j in range(13):
                        a = 12-j if rev else j
                        r = next(it)
                        assert [int(r[k]) for k in ("seed","batch","clustered","pass","arm","exact")]==[
                            seed,b,cluster,p,a,b*16*32*258]
                        assert 0<float(r["us"])<1e5
                        times[b,cluster,a,seed,rev].append(float(r["us"]))
    assert next(it,None) is None
    for b in BATCH:
        for cluster in (0,1):
            for a in range(1,13):
                old,new = [[median(times[b,cluster,i,s,o]) for s in SEEDS for o in (0,1)] for i in (0,a)]
                gains = [100*(1-y/x) for x,y in zip(old,new)]
                yield dict(batch=b,clustered=cluster,arm=a,baseline_us=round(median(old),5),
                           test_us=round(median(new),5),median_gain=round(median(gains),5),
                           min_gain=round(min(gains),5),max_gain=round(max(gains),5),
                           wins=sum(g>0 for g in gains),pairs=len(gains))


def check(timing=False):
    data = list(summarize(read(B/"v66-heads.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in data]==read(B/"v66-heads-summary.csv")
    for b in BATCH:
        for cluster in (0,1):
            rows = [r for r in data if r["batch"]==b and r["clustered"]==cluster]
            print(b,cluster,"median %",*[round(r["median_gain"],1) for r in rows])
    if timing:
        return
    it = iter(read(B/"v66-heads-compute.csv"))
    assert PROBES
    for b,arm in PROBES:
        for name in ("attendTile","eightSplit"):
            r = next(it)
            assert (int(r["batch"]),int(r["arm"]),r["kernel"])==(b,arm,name)
            assert all(0<=float(r[k]) for k in COUNTS)
            print(b,arm,name,*(r[k] for k in ("inst","global_ld","l2_read","long_scoreboard_pct",
                                               "local_ld","registers","occupancy_pct")))
    assert next(it,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["timings"],["export"]):
        raise SystemExit("run with assertions enabled")
    if len(sys.argv)>1:
        save("heads",list(samples()))
        save("heads-summary",list(summarize(read(B/"v66-heads.csv"))))
    if sys.argv[1:]==["export"]:
        save("heads-compute",list(metrics()))
    check(sys.argv[1:]==["timings"])
