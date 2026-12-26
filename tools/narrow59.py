"""Validate narrow Gated DeltaNet input measurements and Compute reports."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from forecast59 import save
from opening58 import B, digest, read
from projections58 import METRICS

METRICS = dict(METRICS, dram_pct="dram__throughput.avg.pct_of_peak_sustained_elapsed")


def exe(path):
    meta = json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert digest(Path(meta["Path"]).read_bytes())==meta["Hash"].lower()
    return meta["Hash"]


def export(with_metrics):
    rows = []
    sha = exe(Path("results/v59-narrow-a"))
    for tag in "ab":
        base=Path("results","v59-narrow-"+tag)
        assert exe(base)==sha
        rows.extend(dict(run=tag,**r) for r in read(base.with_suffix(".csv")))
    save("narrow",rows)
    if not with_metrics:
        return
    counters=[]
    for width in (1,2):
        base=Path("profiles",f"v59-input{width}")
        assert exe(base)==sha
        key,arm=json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert int(key)==width and 1<=int(arm)<=8
        units,ref,new=read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns"
        assert ref["Process ID"]==new["Process ID"]
        assert ("gdnInput" if width==1 else "jointPanel<2, 2, 2, 0, 1>") in ref["Kernel Name"]
        assert f"narrowInput<{width}," in new["Kernel Name"]
        for variant,record in ((0,ref),(arm,new)):
            assert record["CC"]=="8.6"
            counters.append(dict(width=width,arm=variant,grid=record["Grid Size"],threads=record["Block Size"],
                                 **{k:record[m].replace(",","") for k,m in METRICS.items()}))
    save("narrow-compute",counters)


def check(timing_only=False):
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    seen=set()
    for r in read(B/"v59-narrow.csv"):
        t,j,a = map(int,(r["width"],r["pass"],r["arm"]))
        assert t in (1,2) and 0<=j<12 and 0<=a<9 and r["run"] in ("a","b")
        assert int(r["exact"])==t*12352 and float(r["us"])>0
        key=(r["run"],t,j,a)
        assert key not in seen
        seen.add(key)
        groups[t][a][r["run"],j%2].append(float(r["us"]))
    assert len(seen)==2*2*12*9
    print("width arm median_us median_pct_saved worst_pct_saved")
    for t,arms in groups.items():
        for a in sorted(arms):
            matches=[100*(1-median(v)/median(arms[0][order])) for order,v in arms[a].items()]
            us=median(median(v) for v in arms[a].values())
            print(t,a,round(us,3),round(median(matches),2),round(min(matches),2))
    if not timing_only:
        counters=read(B/"v59-narrow-compute.csv")
        assert len(counters)==4
        for t in (1,2):
            ref,test=[r for r in counters if int(r["width"])==t]
            assert int(ref["arm"])==0 and int(test["arm"])==(7 if t==1 else 5)
            assert ref["threads"]==test["threads"]=="(128, 1, 1)"
            assert all(int(r["dram_read"])>26_000_000 and int(r["local_ld"])==0 for r in (ref,test))
            assert all(0<float(r["dram_pct"])<=100 and int(r["inst"])>0 for r in (ref,test))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["timings"],["export"]):
        raise SystemExit("enable assertions and optionally pass timings or export")
    if sys.argv[1:]:
        export(sys.argv[1:] == ["export"])
    check(sys.argv[1:] == ["timings"])
