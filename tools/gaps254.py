"""Translate replay rates into end-to-end budgets. Never combine different runs' best rates."""
import csv
from pathlib import Path
from statistics import mean

from storage226 import save


def read(version,kind):
    with Path(f"benchmarks/v{version}-{kind}.csv").open() as f:
        return list(csv.DictReader(f))


def budgets():
    for version,arm in ((250,"base"),(250,"fade"),(254,"q")):
        prefix=arm+str(version)+"-"
        for s in read(version,"starts"):
            name=s["name"]
            if not name.startswith(prefix):
                continue
            fixed="-fixed-" in name
            rate=316 if fixed else 190
            n=int(s["visible"])-(6 if fixed else 4)
            actual=float(s["seconds"])
            assert abs(n/actual-float(s["pooled_tps"]))<1e-6
            ceiling=n/rate
            work=[t for t in read(version,"fixed" if fixed else "review") if t["name"]==name]
            assert len(work)==(6 if fixed else 4)
            misses=worst=follow=excess=""
            if fixed:
                need=[float(t["elapsed_ms"])/1000-(int(t["visible"])-1)/300 for t in work]
                worst=max(need)
                misses=sum(d>0 for d in need)
            else:
                follow=sum(float(t["last_ms"]) for t in work[1:])/1000
                total=sum(int(t["visible"]) for t in work[1:])
                assert abs(total/follow-float(s["followup_tps"]))<1e-5
                excess=follow-total/148
            yield dict(label=name,seconds=actual,target_s=ceiling,decode_excess_s=actual-ceiling,
                       below_300=misses,worst_excess_s=worst,follow_s=follow,follow_excess_s=excess,
                       prefill_excess_s=float(s["prefill_s"])-(118 if fixed else 155))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    rows=list(budgets())
    assert len(rows)==10
    for workload in ("cache","fixed"):
        group=[t for t in rows if t["label"].startswith("fade250-"+workload)]
        print(workload,mean(t["decode_excess_s"] for t in group),
              mean(t["follow_excess_s"] if workload=="cache" else t["worst_excess_s"] for t in group))
    save("benchmarks/v254-gaps.csv",rows)
