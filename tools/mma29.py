"""Summarize two independent graph sweeps by shape and kernel."""
from collections import defaultdict
import csv, statistics
from pathlib import Path
def read(trial):
    data=defaultdict(lambda:defaultdict(list))
    with Path(f"results/v29-mma-{trial}.csv").open(encoding="utf-8-sig") as f:
        for r,k,b,i,p,us in csv.reader(f):
            v=data[int(r),int(k),int(b)][int(i)]
            assert len(v)==int(p)
            v.append(float(us))
    assert len(data)==7
    for t in data.values():
        assert len(t)==13 and all(len(v)==8 and min(v)>0 for v in t.values())
    return data

if __name__=="__main__":
    a,b=map(read,"ab")
    for shape,points in a.items():
        def measure(i):
            m,n=statistics.median(points[i]),statistics.median(b[shape][i])
            return (round((m+n)/2,3),i,round(m,3),round(n,3))
        print(shape,"cuBLAS",measure(0),"top",sorted(map(measure,range(1,13)))[:4])
