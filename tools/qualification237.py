"""Matched Dynamic Q5_K_M runs. See the v236 build and the v223 fixture options."""
from pathlib import Path
from qualification234 import paired, heldout, aggregate, telemetry, paging, read
from runs233 import ROOT, counters, report, save

ORDER = ["q237-cache-a","q237-fixed-a","ref237-fixed-a","ref237-cache-a","ref237-cache-b","ref237-fixed-b","q237-fixed-b","q237-cache-b"]
M = "9643aad326cbe6fa322ef7a0c6113265a376780e7d4597c47d0509b5f5dd9e10"


def phases(label, samples):
    """Align one-second Windows counters to the nearest preceding board sample."""
    from datetime import datetime
    import csv
    from bisect import bisect_right
    from statistics import mean
    from qualification234 import telemetry
    info=telemetry(label)
    def stamp(r):
        return datetime.strptime(r,"%Y/%m/%d %H:%M:%S.%f")
    with (ROOT/label/"gpu.csv").open() as f:
        gpu=list(csv.DictReader(f,skipinitialspace=True))
    clocks=[stamp(r["timestamp"]) for r in gpu]
    intervals={}
    for a,b in zip(samples,samples[1:]):
        time=stamp(b["time"])
        if not clocks[0]<=time<=clocks[-1]: continue
        sec=(time-clocks[0]).total_seconds()
        util=int(gpu[bisect_right(clocks,time)-1]["utilization.gpu [%]"])
        phase=("load" if sec<info["approx_start"] else "after" if sec>=info["approx_end"]
               else "prefill-below-50" if util<50 else "prefill-active")
        seconds=(time-stamp(a["time"])).total_seconds()
        intervals.setdefault(phase,[]).append((seconds,int(b["disk_bytes_s"]),int(b["pages_in_s"]),util))
    for phase,series in intervals.items():
        yield dict(label=label,phase=phase,samples=len(series),seconds=sum(v[0] for v in series),
                   disk_read_bytes=round(sum(v[0]*v[1] for v in series)),
                   system_pages_in=round(sum(v[0]*v[2] for v in series)),
                   avg_gpu_util=mean(v[3] for v in series))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    rows=paired(ORDER,M)
    independent=[r for c in ("mail","batch") for r in heldout(c,237,M)]
    report("benchmarks/v237",ORDER)
    save("benchmarks/v237-draws.csv",rows)
    save("benchmarks/v237-holdouts.csv",independent)
    save("benchmarks/v237-independent-memory.csv",[counters(l) for l in dict.fromkeys(r["name"] for r in independent)])
    save("benchmarks/v237-utilization.csv",[telemetry(label) for label in ORDER])
    save("benchmarks/v237-paging.csv",[paging(label,read(ROOT,"paging237.csv")) for label in ORDER[2:]])
    save("benchmarks/v237-phases.csv",[r for l in ORDER[2:] for r in phases(l,read(ROOT,"paging237.csv"))])
    save("benchmarks/v237-aggregate.csv",list(aggregate(Path("benchmarks"),rows,237,M,"v35-Q5_K_M")))
