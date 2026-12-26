"""Alternate-order grouped prompt products. Report each role and batch separately."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

def read(path):
    gold={}
    times=defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith(("exact ","timing ")): continue
        r=dict(t.split("=") for t in line.split()[1:])
        key=(int(r["layer"]),r["role"],int(r["batch"]),int(r["seed"]))
        if line.startswith("exact "):
            assert key not in gold
            gold[key]=int(r["count"])
            assert gold[key]==key[2]*8*(2048 if key[1]=="down" else 512)
        else:
            assert key in gold
            v=times[key,int(r["arm"])]
            assert len(v)==int(r["pass"])
            v.append(float(r["us"]))
    assert len(gold)==16 and len(times)==96 and all(len(v)==8 for v in times.values())
    print(path,sum(gold.values()),"values verified per arm")
    for l,role in ((0,"gate"),(25,"up"),(0,"down"),(25,"down")):
        print(l,role)
        for b in (240,256):
            for seed in (22,107):
                sample=[median(times[(l,role,b,seed),a]) for a in range(6)]
                print(b,seed,round(sample[0],2),"us",*[round(100*(s/sample[0]-1),2) for s in sample[1:]])
    return times

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for p in sys.argv[1:]: read(p)
