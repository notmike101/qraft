"""Median graph times for the page selector. Synthetic inputs only."""
from pathlib import Path
from collections import defaultdict
import csv
from statistics import median

def read(tag):
    folder=Path("results")
    assert "exact pages" in (folder/f"v22-pages-{tag}.log").read_text(encoding="utf-8-sig")
    data=defaultdict(list)
    with (folder/f"v22-pages-{tag}.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            end,b,arm,step,fallback=[int(row[k]) for k in ("end","batch","arm","pass","fallback")]
            items=data[end,b,arm]
            assert step==len(items) and 0<=fallback<=b
            items.append((float(row["us"]),fallback))
    assert len(data)==126 and all(len(v)==8 for v in data.values())
    return {k:(median(x[0] for x in v),v[0][1]) for k,v in data.items()}


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    data=[read(t) for t in "ab"]
    print("end width, control A/B us, arms 1 to 6 as us/fallbacks, best worst ratio")
    for end in (150512,192574,262144):
        for b in (1,2,3,4,6,8):
            costs=[[d[end,b,a][0] for d in data] for a in range(7)]
            print(end,b,*[round(t,2) for t in costs[0]],
                  *[f"{median(costs[a]):.2f}/{data[0][end,b,a][1]}" for a in range(1,7)],
                  min(range(7),key=lambda a:max(x/y for x,y in zip(costs[a],costs[0]))))
