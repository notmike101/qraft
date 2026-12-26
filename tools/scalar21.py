"""Summarize paired, exact single-token expert replays at three 150K offsets."""
from gates19 import read
from statistics import median
from pathlib import Path

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    runs=[read(Path(f"results/v21-single-{tag}.log"),3) for tag in "ab"]
    assert runs[0][1]==runs[1][1]
    print("layers",runs[0][1])
    for q in sorted(runs[0][1]):
        print("type",q,"median us per layer by offset for both starts, mean and worst % changes")
        def values(arm):
            return [t[o,1,q,arm] for t,layers in runs for o in (24,96,168)]
        base=values(0)
        for a in range(14):
            vals=values(a)
            ratios=[100*(v/r-1) for v,r in zip(vals,base)]
            print(a,*[round(v,3) for v in vals],round(sum(ratios)/6,2),round(max(ratios),2))
