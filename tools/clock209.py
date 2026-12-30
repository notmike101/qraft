"""How well does inverse SM clock scaling explain repeated *unchanged* starts?"""
from statistics import mean,median
import sys

from opening58 import B,read
from request_pairs import starts
import trials147
import trials148
import trials149
import trials154
import trials179
import trials192
import trials209

HISTORY = (trials147,trials148,trials149,trials154,trials179,trials192)


def pairs(module,agent,candidate=False):
    series = module.PAIRS
    version = series.version
    power = read(B/f"v{version}-power.csv")
    # v147 introduced eight chunks. Later studies have it as the unchanged arm.
    enabled = (version==147) != candidate
    assert not candidate or version==209
    found = []
    for label,workload,on,turns in starts(series):
        if agent!=workload or on!=enabled:
            continue
        first = turns[0]
        assert int(first["eight_chunks"])==1 and int(first["pair_values"])==1
        assert first["binary_sha256"]==series.binary
        row, = [r for r in power if r["label"]==label]
        duration = float(first["prefill_ms"])/1000
        freq = float(row["mean_mhz"])
        assert 0.95*duration<float(row["observed_s"])<=duration and freq>0
        found.append((duration,freq))
    a,b = found
    return a,b


def errors(runs):
    (ta,fa),(tb,fb) = runs
    return abs(ta-tb),abs(ta*fa/fb-tb)


def report(include_latest):
    for agent in (False,True):
        print("review" if agent else "fixed")
        cases = [pairs(module,agent) for module in HISTORY]
        raw,scaled = zip(*(errors(pair) for pair in cases))
        print("six historical repeats, absolute error unchanged / inverse scaling (s)")
        print("median",median(raw),median(scaled),"mean",mean(raw),mean(scaled),
              "lower with clock",sum(x>y for x,y in zip(raw,scaled)))
        if not include_latest:
            continue
        for candidate in (False,True):
            runs = pairs(trials209,agent,candidate)
            target = 135 if agent else 100
            print("candidate" if candidate else "control","absolute errors",errors(runs),
                  "mean MHz",mean(f for t,f in runs),
                  "idealized MHz for target",mean(t*f for t,f in runs)/target)
    if include_latest:
        rows = read(B/"v209-clock-summary.csv")
        for phase in ("prefill","first_reply"):
            group = [r for r in rows if r["phase"]==phase]
            assert len(group)==8
            print(phase,"poll totals",{k:sum(int(r[k]) for r in group)
                  for k in ("samples","idle","power","sw_thermal","hw_thermal","brake")})
            print("span, SW thermal, HW thermal seconds",sum(float(r["span_s"]) for r in group),
                  *(sum(int(r[k+"_us"]) for r in group)/1e6 for k in ("sw_thermal","hw_thermal")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["history"]):
        raise SystemExit("Enable assertions. Optional history excludes the new repeats.")
    report(len(sys.argv)==1)
