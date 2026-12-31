"""Estimate how much resident down work could fit into observed v258 stalls."""
from contextlib import closing
from pathlib import Path
import sqlite3
from statistics import median
import csv
from storage226 import save


def overlap(case):
    uri=(Path("profiles")/f"v258-{case}.sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        def kernels(name):
            return db.execute("""SELECT start,end,gridY FROM CUPTI_ACTIVITY_KIND_KERNEL
              JOIN StringIds ON shortName=id WHERE value=? ORDER BY start""",(name,)).fetchall()
        gate=kernels("tiledGate")
        cold=kernels("coldGate")
        down=kernels("panelDown")
    assert len(gate)==len(cold)==len(down)==(2880 if case=="fixed" else 22440)
    prior=0
    for (a,b,_),(c,d,_),(e,f,y) in zip(gate,cold,down,strict=True):
        assert prior<min(b,d) and max(b,d)<f and e>=max(b,d)-2000
        prior=f
        yield y//8,max(0,d-b),f-e


def study():
    rows=[]
    for case in ("fixed","cache"):
        data=list(overlap(case))
        for width in (2,3,4,6,8):
            pairs=[(t,ns) for b,t,ns in data if b==width]
            rows.append(dict(case=case,width=width,calls=len(pairs),
                 late_50us=sum(t>50000 for t,ns in pairs),cold_lag_ns=sum(t for t,ns in pairs),
                 panel_ns=sum(ns for t,ns in pairs),overlap_ceiling_ns=sum(min(t,ns) for t,ns in pairs)))
        print(case,sum(r["overlap_ceiling_ns"] for r in rows if r["case"]==case)/1e6)
    return rows


def probe():
    import re
    with open("results/v263-panel.csv") as f:
        samples=list(csv.DictReader(f))
    assert len(samples)==600
    grid=[(b,n) for b in (2,3,4,6,8) for n in (0,1,2,4,8)]
    checks=[dict(re.findall(r"(\w+)=(\d+)",s)) for s in Path("results/v263-words.log").read_text().splitlines()]
    assert len(checks)==78 and all(int(r["words"])==18432*int(r["width"]) and r["passed"]=="1" for r in checks)
    assert [(int(r["width"]),int(r["misses"]),int(r["mode"])) for r in checks]==[
        (b,n,a) for b,n in grid+[(8,64)] for a in range(3)]
    results=[]
    for b,n in grid:
        group=[r for r in samples if int(r["width"])==b and int(r["misses"])==n]
        def time(a):
            values=[float(r["us"]) for r in group if int(r["mode"])==a]
            assert len(values)==8 and min(values)>0
            return median(values)
        base,trial=time(1),time(2)
        results.append(dict(width=b,misses=n,serial_us=time(0),base_us=base,split_us=trial,
                            saved_us=base-trial,delta_pct=(trial/base-1)*100))
        print(b,n,round(base,1),round(trial,1),round(base-trial,1))
    return samples,checks,results


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    ceiling=study()
    samples,checks,results=probe()
    for suffix,rows in (("timeline",ceiling),("events",samples),("guards",checks),("probe",results)):
        save(f"benchmarks/v263-{suffix}.csv",rows)
