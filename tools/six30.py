"""Rank signed Q6 layouts at observed v29 widths, separately per capture."""
from collections import defaultdict
from statistics import median,mean
import csv
from pathlib import Path
from gates19 import read
import sys

fixed={1:104,2:72,3:58,4:86,6:80,8:146}
agent={1:1157,2:727,3:232,4:235,6:106,8:39}

def heads(side,tag="six"):
    data=defaultdict(list)
    with Path(f"results/v30-{tag}-{side}.csv").open(encoding="utf-8-sig") as f:
        for line in csv.reader(f):
            w,a,p,n=map(int,line[:4])
            assert w in fixed and n==248320*w and p==len(data[w,a])
            data[w,a].append(float(line[-1]))
    assert len(data)==(78 if tag=="six" else 39) and all(len(x)==8 and min(x)>0 for x in data.values())
    return {k:median(v) for k,v in data.items()}

def head(tag="six"):
    trials=[heads(side,tag) for side in "ab"]
    for w in (fixed if tag=="six" else [4,6,8]):
        def score(a):
            times=[round(r[w,a],2) for r in trials]
            return (round(max(r[w,a]/r[w,0]-1 for r in trials)*100,2),a,times)
        print(w,score(0),sorted(score(a) for a in range(1,13))[:4])

def down():
    routes=[]
    for side in "ab":
        data,layers=read(f"results/v30-down-{side}.log")
        assert layers=={13:16,14:24}
        routes.extend((data,o) for o in (24,96))
    for q in (13,14):
        for label,weights in [("fixed",fixed),("agent",agent)]:
            def score(a):
                def cost(r,offset,arm):
                    return sum(r[offset,w,q,arm]*n for w,n in weights.items() if w!=1)
                ratios=[round(100*(cost(r,o,a)/cost(r,o,0)-1),3) for r,o in routes]
                return round(mean(ratios),3),max(ratios),a,ratios
            print(q,label,"average, worst, arm, samples")
            for t in sorted(score(a) for a in range(14))[:6]: print(*t)
if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    if "relax" in sys.argv: head("relax")
    if "wide" in sys.argv: head("wide")
    if "head" in sys.argv: head()
    if "down" in sys.argv: down()
