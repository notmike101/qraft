"""Account for deliberate idle time and three complete prefill sweeps per start."""
from pathlib import Path
from statistics import mean
import sys

import clocks68
from cooling210 import CONTROL, RUNS, WAITS, save
from opening58 import B,read
from request_pairs import starts, stream, follow
import thermal71
import trials62
import trials65
import trials74
import trials147

ENDS = (79872,153088,192256)


def export():
    save("idle",[row for name,_,_ in RUNS for row in read(Path(f"results/v210-{name}-idle.csv"))])
    save("attempts",list(trials65.attempts(CONTROL)))
    save("settings",list(trials74.settings(CONTROL)))
    trials62.export(CONTROL)
    save("clocks",list(clocks68.samples(210,RUNS)))
    samples = read(B/"v210-clocks.csv")
    save("clock-summary",list(clocks68.summarize(samples,RUNS,"paired_experts")))
    save("power",list(thermal71.windows(samples,RUNS,"paired_experts")))
    save("sweeps",list(intervals()))


def elapsed(rows,delay):
    assert all(int(r["requested_s"])==delay and float(r["memory.free"])>=23000
               and float(r["power.limit"])==350 and float(r["utilization.gpu"])<=5 for r in rows)
    dt = [float(r["elapsed_s"]) for r in rows]
    assert dt and 0<=dt[0]<2 and all(0<b-a<7 for a,b in zip(dt,dt[1:]))
    assert delay<=dt[-1]<delay+2
    return dt[-1]


def window(group,begin,end):
    samples = [r for r in group if r["phase"]=="prefill" and begin<=float(r["seconds"])<=end]
    times = [float(r["seconds"]) for r in samples]
    assert len(samples)>=10 and times[0]-begin<1 and end-times[-1]<1
    gaps = [b-a for a,b in zip(times,times[1:])]
    assert min(gaps)>0 and max(gaps)<2
    span = times[-1]-times[0]
    def avg(key):
        vals = [float(r[key]) for r in samples]
        return round(sum(dt*(x+y)/2 for dt,x,y in zip(gaps,vals[:-1],vals[1:],strict=True))/span,3)
    def delta(key):
        counts = [int(r[key+"_us"]) for r in samples]
        assert sorted(counts)==counts
        return counts[-1]-counts[0]
    return dict(samples=len(samples),span_s=round(span,6),sm_mhz=avg("sm_mhz"),watts=avg("watts"),
                core_c=avg("core_c"),gpu_pct=avg("gpu_pct"),idle=sum(int(r["idle"]) for r in samples),
                **{key+"_us":delta(key) for key in clocks68.COUNTERS})


def intervals():
    samples = read(B/"v210-clocks.csv")
    chunks = read(B/"v210-chunks.csv")
    for name,_,_,turns in starts(CONTROL):
        group = [r for r in samples if r["label"]==name]
        rows = [r for r in chunks if r["label"]==name]
        assert tuple(int(r["pos"]) for r in rows)==(*ENDS,192384,192574)
        offset = float(turns[0]["load_ms"])/1000
        prior = 0
        for r in rows[:3]:
            end = float(r["time"])
            # Use the same trimmed boundaries as clocks68 and omit transitions.
            stats = window(group,offset+prior+2,offset+end-1)
            yield dict(label=name,pos=int(r["pos"]),seconds=round(end-prior,6),**stats)
            prior = end


def check():
    trials65.check(CONTROL)
    trials147.check_windows(CONTROL)
    clocks68.check(210,RUNS,"paired_experts")
    idle = read(B/"v210-idle.csv")
    phases = read(B/"v210-sweeps.csv")
    hw = read(B/"v210-hardware.csv")
    assert [{k:str(v) for k,v in r.items()} for r in intervals()]==phases
    assert {r["label"] for r in idle}=={run[0] for run in RUNS}
    assert all(int(r["before_free_mib"])>=23000 and int(r["min_available"])>=16384*2**20 for r in hw)
    assert all(int(r["vram_mib"])==640 and int(r["ram_mib"])==16384 and int(r["workers"])==8
               for r in read(B/"v210-settings.csv"))
    runs = []
    for (name,_,_,turns),delay in zip(starts(CONTROL),WAITS,strict=True):
        polling = [r for r in idle if r["label"]==name]
        cost = elapsed(polling,delay)
        rows = [r for r in phases if r["label"]==name]
        first = turns[0]
        prefill = float(first["prefill_ms"])/1000
        wall = float(first["process_s"])
        durations = [float(r["seconds"]) for r in rows]
        result = dict(delay=delay,initial=float(polling[-1]["temperature.gpu"]),
                      early=durations[0],middle=durations[1],late=durations[2],tail=prefill-sum(durations),
                      prefill=prefill,ttft=float(first["ttft_ms"])/1000,stream=stream(turns),
                      follow=follow(turns[1:]),wall=wall,combined=wall+cost)
        runs.append(result)
        print(name,{k:round(v,4) for k,v in result.items()})
        print("mean SM MHz",*(r["sm_mhz"] for r in rows))
    for a,b in (runs[:2],runs[2:]):
        fast,slow = sorted((a,b),key=lambda r:r["delay"])
        print("short minus long, s",{k:round(fast[k]-slow[k],4)
              for k in ("early","middle","late","tail","prefill","ttft","wall","combined")})
    for delay in (0,90):
        group = [r for r in runs if r["delay"]==delay]
        print(delay,"mean seconds",{k:round(mean(r[k] for r in group),4)
              for k in ("prefill","ttft","wall","combined")})


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires the private v210 logs.")
    if sys.argv[1:]:
        export()
    check()
