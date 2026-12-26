from collections import defaultdict
from statistics import median
from pathlib import Path

def read(side):
    data=defaultdict(list)
    checks={}
    for row in Path(f"results/v32-window-{side}.log").read_text(encoding="utf-8-sig").splitlines():
        if row.startswith("offset="):
            r=dict(x.split("=") for x in row.split())
            assert int(r["paths"])==22 and float(r["worst"])<.003
            checks[int(r["offset"])]=float(r["worst"])
        else:
            i,kind,shape,time=row.split()
            assert len(data[kind,shape])==int(i) and float(time)>0
            data[kind,shape].append(float(time))
    assert len(data)==22 and all(len(v)==10 for v in data.values())
    assert set(checks)=={0,1,7,61,504,2050,8191}
    print(side,"max rel L2",max(checks.values()))
    return {k:median(v) for k,v in data.items()}

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    a,b=map(read,"ab")
    for kind in ("scores","both"):
        print(kind,"median us, slower relative change %")
        def score(k):
            return max(r[k]/r[kind,"simt"] for r in (a,b))
        for k in sorted((k for k in a if k[0]==kind),key=score):
            print(k[1],round(a[k],3),round(b[k],3),round(100*(score(k)-1),2))
