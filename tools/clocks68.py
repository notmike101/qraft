"""Read the original clock log and separate P-states from NVIDIA clock event reasons."""
import csv
from collections import Counter
from datetime import datetime
from statistics import median
import sys

from opening58 import B, process, read
from session68 import save
from trials68 import RUNS


EVENTS = ("idle", "power", "sw_thermal", "hw_thermal", "brake")
COUNTERS = EVENTS[1:]


def samples(version=68, runs=RUNS):
    requests = read(B/f"v{version}-trials.csv")
    for name,_,_ in runs:
        root,meta = process(name)
        first = next(r for r in requests if r["label"]==name)
        begin = datetime.fromisoformat(meta["started"])
        load = float(first["load_ms"])/1000
        cold = load+float(first["prefill_ms"])/1000
        ttft = load+float(first["ttft_ms"])/1000
        last = load+float(first["last_ms"])/1000
        with (root/"clocklog.csv").open(newline="") as stream:
            raw = csv.reader(stream, skipinitialspace=True)
            columns = next(raw)
            assert len(columns)==19 and columns[9]=="pstate"
            assert columns[10:15]==["clocks_event_reasons."+s for s in
                ("gpu_idle","sw_power_cap","sw_thermal_slowdown","hw_thermal_slowdown","hw_power_brake_slowdown")]
            assert columns[15:]==[key.replace("reasons.", "reasons_counters.")+" [us]" for key in columns[11:15]]
            base = None
            for r in raw:
                assert len(r)==len(columns)
                stamp = datetime.strptime(r[0],"%Y/%m/%d %H:%M:%S.%f")
                elapsed = round((stamp-begin).total_seconds(),6)
                # Use the established host-sample windows, trimming transitions.
                if load+2<=elapsed<=cold-1:
                    window = "prefill"
                elif ttft+0.15<=elapsed<=last-0.10:
                    window = "first_reply"
                else:
                    window = "other"
                assert all(x in {"Active","Not Active"} for x in r[10:15])
                total = list(map(int,r[15:]))
                if base is None:
                    base = total
                yield dict(label=name,seconds=elapsed,phase=window,gpu_pct=int(r[2]),
                           core_c=float(r[3]),watts=float(r[4]),sm_mhz=int(r[5]),mem_mhz=int(r[6]),
                           pstate=r[9],**{k:int(v=="Active") for k,v in zip(EVENTS,r[10:15],strict=True)},
                           **{k+"_us":x-y for k,x,y in zip(COUNTERS,total,base,strict=True)})


def summarize(rows, runs=RUNS, option="host_overlap"):
    for name,agent,on in runs:
        group = [r for r in rows if r["label"]==name]
        for a,b in zip(group,group[1:]):
            assert float(a["seconds"])<float(b["seconds"])
            for k in COUNTERS:
                assert int(b[k+"_us"])>=int(a[k+"_us"])
        for phase in ("prefill","first_reply"):
            data = [r for r in group if r["phase"]==phase]
            assert data
            def values(k):
                return [float(r[k]) for r in data]
            span = float(data[-1]["seconds"])-float(data[0]["seconds"])
            delta = {k+"_us":int(data[-1][k+"_us"])-int(data[0][k+"_us"]) for k in COUNTERS}
            sm = values("sm_mhz")
            yield dict(label=name,case="agent" if agent else "fixed",**{option:int(on)},
                       phase=phase,samples=len(data),span_s=round(span,6),
                       states="|".join(sorted({r["pstate"] for r in data})),
                       sm_min=int(min(sm)),sm_median=median(sm),sm_max=int(max(sm)),
                       mem_min=int(min(values("mem_mhz"))),mem_max=int(max(values("mem_mhz"))),
                       peak_c=max(values("core_c")),gpu_median=median(values("gpu_pct")),
                       **{k:int(sum(values(k))) for k in EVENTS},**delta)


def check(version=68, runs=RUNS, option="host_overlap"):
    rows = read(B/f"v{version}-clocks.csv")
    stats = read(B/f"v{version}-clock-summary.csv")
    hardware = read(B/f"v{version}-hardware.csv")
    assert set(r["label"] for r in rows)=={r[0] for r in runs}
    for detail,published in zip(summarize(rows,runs,option),stats,strict=True):
        assert {k:str(v) for k,v in detail.items()}==published
        ref, = [r for r in hardware if (r["label"],r["phase"])==(detail["label"],detail["phase"])]
        assert detail["samples"]==int(ref["gpu_samples"])
        assert detail["sm_median"]==float(ref["sm_mhz"]) and detail["peak_c"]==float(ref["max_temp_c"])
        assert detail["gpu_median"]==float(ref["gpu_pct"])
    for phase in ("prefill","first_reply"):
        group = [r for r in rows if r["phase"]==phase]
        summary = [r for r in stats if r["phase"]==phase]
        print(phase,len(group),Counter(x["pstate"] for x in group))
        print("active samples", {k:sum(int(r[k]) for r in group) for k in EVENTS})
        print("covered s",round(sum(float(r["span_s"]) for r in summary),3),
              "event seconds", {k:round(sum(int(r[k+"_us"]) for r in summary)/1e6,4) for k in COUNTERS})
        for k in ("sm_mhz","mem_mhz","core_c","gpu_pct","watts"):
            data=[float(r[k]) for r in group]
            print(k,min(data),median(data),max(data))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("enable assertions")
    if sys.argv[1:]:
        save("clocks",list(samples()))
        save("clock-summary",list(summarize(read(B/"v68-clocks.csv"))))
    check()
