"""Check raw per-row comparison counts and rank by two independent sweeps."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re

def read(label):
    measures = defaultdict(list)
    for line in Path(f"results/v20-joint-{label}.log").read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("qsa="):
            continue
        layout,b,n,step,arm,us = re.fullmatch(
            r"qsa=(\d) width=(\d) exact=(\d+) pass=(\d) arm=(\d+) us=([0-9.]+)",line).groups()
        layout,b,n,step,arm=map(int,(layout,b,n,step,arm))
        assert n==b*(9216 if layout else 12352)
        series=measures[layout,b,arm]
        assert len(series)==step and float(us)>0
        series.append(float(us))
    assert len(measures)==110 and all(len(v)==8 for v in measures.values())
    return {k:median(v) for k,v in measures.items()}

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    data=[read(tag) for tag in "ab"]
    for layout in (0,1):
        for width in (2,3,4,6,8):
            rows=[tuple(run[layout,width,i] for run in data) for i in range(11)]
            base=rows[0]
            order=sorted(range(11),key=lambda a:max(x/y for x,y in zip(rows[a],base)))
            print("QSA" if layout else "GDN",width,"reference",round(base[0],2),round(base[1],2),
                  "best",[(i,*[round(x,2) for x in rows[i]]) for i in order[:4]])
