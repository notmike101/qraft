"""Per-request time budgets if the measured Q5_K_M output trajectory is fixed.

All inputs are published. No weights, profiles, private histories or GPU needed.
"""
from csv import DictReader, DictWriter
from pathlib import Path
from statistics import mean
import sys


def read(name):
    with Path(f"benchmarks/v240-{name}.csv").open() as f:
        return [r for r in DictReader(f) if r["name"].startswith("panel240-")]


def budget(metric, actual, limit, run="both"):
    assert actual>0 and limit>0
    return dict(metric=metric,run=run,observed_ms=actual,budget_ms=limit,
                must_save_ms=max(0,actual-limit),passed=actual<=limit)


def evaluate():
    starts=read("starts")
    for workload,limit in (("fixed",118),("cache",155)):
        samples=[float(r["prefill_s"]) for r in starts if workload in r["name"]]
        assert len(samples)==2
        yield budget(workload+"_prefill",mean(samples)*1000,limit*1000)
    fixed=read("fixed")
    review=read("review")
    assert len(fixed)==12 and len(review)==8
    for r in fixed:
        yield budget("seed_"+r["seed"],float(r["elapsed_ms"]),
                     1000*(int(r["visible"])-1)/300,r["name"])
    for name,rows,rate in (("fixed",fixed,316),("review",review,190)):
        intervals=sum(int(r["visible"])-1 for r in rows)
        elapsed=sum(float(r["elapsed_ms"]) if name=="fixed" else
                    float(r["last_ms"])-float(r["ttft_ms"]) for r in rows)
        yield budget(name+"_pooled_mean_time",elapsed/2,500*intervals/rate)
    for run in sorted({r["name"] for r in review}):
        follow=[r for r in review if r["name"]==run and int(r["turn"])>0]
        assert len(follow)==3
        elapsed=sum(float(r["last_ms"]) for r in follow)
        tokens=sum(int(r["visible"]) for r in follow)
        assert abs(1000*tokens/elapsed-float(follow[0]["followup_tps"]))<1e-6
        yield budget("followups",elapsed,1000*tokens/148,run)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    rows=list(evaluate())
    out=DictWriter(sys.stdout, fieldnames=rows[0].keys(),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
