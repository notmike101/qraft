"""Compare full replay sweeps. Report per-shape medians and time changes, not tok/s."""
from collections import defaultdict
from pathlib import Path
from statistics import median, mean
import sys
from gates19 import read as read_gate

# From the v32 fixed and cache runs, ignoring the scalar path.
WIDTHS = (2,3,4,6,8)
MIXES = {"fixed":(69,58,86,79,147), "cache":(727,231,235,106,39)}

def panel(side):
    times = defaultdict(list)
    for line in Path(f"results/v33-panel-{side}.log").read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("qsa="):
            continue
        row = dict(s.split("=") for s in line.split())
        q,t,a = (int(row[k]) for k in ("qsa","width","arm"))
        assert t in WIDTHS and q in (0,1) and 0<=a<=10
        assert int(row["exact"]) == (9216 if q else 12352)*t
        cell=times[q,t,a]
        assert len(cell)==int(row["pass"]) and float(row["us"])>0
        cell.append(float(row["us"]))
    assert len(times)==110 and all(len(v)==8 for v in times.values())
    return {k:median(v) for k,v in times.items()}

def panels():
    samples=[panel(side) for side in "ab"]
    for q in range(2):
        for t in WIDTHS:
            def change(a):
                return [100*(d[q,t,a]/d[q,t,0]-1) for d in samples]
            # Rank by the less favorable measurement. Leave ties at baseline.
            ranked=sorted(range(11), key=lambda a:max(change(a)))
            print("QSA" if q else "GDN",t,"control us",*[round(d[q,t,0],3) for d in samples],
                  "best arm",ranked[0],"changes %",*[round(n,2) for n in change(ranked[0])])
            for arm in range(11):
                print("  arm",arm,"changes %",*[round(n,2) for n in change(arm)])

def gates():
    captures=[]
    for side in "ab":
        data,layers=read_gate(f"results/v33-gate-{side}.log")
        assert layers=={12:24,13:16}
        captures.extend((data,o) for o in (24,96))
    for q in (12,13):
        for mix,weights in MIXES.items():
            def changes(arm):
                def cost(a):
                    return sum(d[o,t,q,a]*w for t,w in zip(WIDTHS,weights))
                values=[]
                for d,o in captures:
                    values.append(100*(cost(arm)/cost(0)-1))
                return round(mean(values),3),arm,[round(v,3) for v in values]
            print(q,mix,"mean change %, arm, four changes %")
            for row in sorted(changes(i) for i in range(14)):
                print(*row)

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for name in (sys.argv[1:] or ["gate","panel"]):
        {"gate":gates,"panel":panels}[name]()
