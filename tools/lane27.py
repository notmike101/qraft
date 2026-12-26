"""Screen paired CUDA microbenchmarks. Require both repetitions to improve."""
from pathlib import Path
from statistics import median
import re
import sys

def hc(side,group):
    kind="group" if group else "hc"
    raw=Path(f"results/v27-{kind}-{side}.log").read_text(encoding="utf-8-sig")
    rows=re.findall(r"width=(\d+) mode=(\d+) exact=(\d+) median_us=([\d.]+)",raw)
    assert len(rows)==(88 if group else 132)
    return {(int(b),int(m)):float(t) for b,m,n,t in rows if int(n)==16644*int(b)}

def joint(side):
    raw=Path(f"results/v27-panel-{side}.log").read_text(encoding="utf-8-sig")
    runs={}
    for q,b,n,i,a,t in re.findall(r"qsa=(\d+) width=(\d+) exact=(\d+) pass=(\d+) arm=(\d+) us=([\d.]+)",raw):
        assert int(n)==int(b)*(9216 if int(q) else 12352)
        runs.setdefault((int(q),int(b),int(a)),{})[int(i)]=float(t)
    assert all(len(x)==8 for x in runs.values())
    return {k:median(v.values()) for k,v in runs.items()}

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    panels="panel" in sys.argv
    group="group" in sys.argv
    times=[joint(s) if panels else hc(s,group) for s in "ab"]
    for q in ([0,1] if panels else [None]):
        for b in ((2,4,6,8) if group else (1,2,3,4,6,8)):
            key=lambda arm:(q,b,arm) if panels else (b,arm)
            base=key(0 if panels or b<4 else 1)
            def score(arm):
                pct=[round((table[key(arm)]/table[base]-1)*100,2) for table in times]
                return max(pct),arm,pct
            ranks=sorted(score(a) for a in range(1+max(k[-1] for k in times[0])))
            print(q,b,"baseline us",*[round(t[base],3) for t in times],"best worst % / arm / both %",ranks[:3])
            if group:
                print("selected",score(12 if b>=4 else 3))
            elif not panels:
                print("unchanged layout",next(x for x in ranks if x[1] in (0,1,6,7,8,9,14,15,16,17)))
