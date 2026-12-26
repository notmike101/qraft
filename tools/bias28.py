"""Compare byte-exact gate replays at both offsets and in two processes."""
from gates19 import read
from pathlib import Path
from statistics import mean
import sys

def compare(tag="bias",single=False):
    reps=[read(Path("results")/f"v28-{tag}-{i}.log",3 if single else 10) for i in ("a","b")]
    weights={1:1} if single else {2:69,3:57,4:87,6:80,8:146}
    times=[r[0] for r in reps]
    assert reps[0][1]==reps[1][1]=={12:24,13:16}
    def summary(q,widths,arm):
        changes=[]
        for data in times:
            for o in ((24,96,168) if single else (24,96)):
                def cost(i):
                    return sum(data[o,b,q,i]*weights[b] for b in widths)/sum(weights[b] for b in widths)
                changes.append(round((cost(arm)/cost(0)-1)*100,3))
        return round(mean(changes),3),max(changes),arm,changes
    for q in (12,13):
        print("type",q,"weighted mean, worst, arm, all changes %")
        for result in sorted(summary(q,weights,i) for i in range(14)):
            print(*result)
        for w in weights:
            print("width",w,sorted(summary(q,[w],i) for i in range(14))[:3])

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    compare(sys.argv[1] if len(sys.argv)>1 else "bias","--single" in sys.argv)
