"""Rank exact full prefill projections by the worse of two median ratios."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


def read(tag):
    data=defaultdict(list)
    with Path(f"results/v29-lane-{tag}.csv").open(encoding="utf-8-sig") as f:
        rows=csv.DictReader(line for line in f if line.startswith(("rows,","8192,","12288,")))
        for item in rows:
            m,n,arm,step,total=(int(item[k]) for k in ("rows","batch","arm","pass","exact"))
            assert m in (12288,8192) and n in (240,256) and arm in range(17)
            observations=data[m,n,arm]
            assert total==m*n and step==len(observations) and float(item["us"])>0
            observations.append(float(item["us"]))
    assert len(data)==68 and all(len(v)==8 for v in data.values())
    return {k:median(v) for k,v in data.items()}


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    runs=[read(t) for t in "ab"]
    for m in (12288,8192):
        for n in (256,240):
            samples=[[r[m,n,i] for r in runs] for i in range(17)]
            def ratio(i):
                return max(x/y for x,y in zip(samples[i],samples[0]))
            print(m,n,"ref us",*[round(x,2) for x in samples[0]],"top four arms, us, worst change %")
            for arm in sorted(range(1,17),key=ratio)[:4]:
                print(" ",arm,*[round(x,2) for x in samples[arm]],round(100*(ratio(arm)-1),2))

