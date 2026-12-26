"""Verify v63 Q8 projection timings and separate Nsight Compute captures."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read
from trials63 import save
from zip60 import COUNTERS, SHAPES

BINARY = {
    "residual": "6c74f212a5fc50b4907f049eb239e57fdbac3ec91081fb188bb5ae678f80f40a",
    "input": "ecef2fa18bbbf4b34bba8e87e06edf6ac409f4ff2913121132ba23c270552d3d",
}
MATRICES = {
    "blk.0.hc_attn_down_inject.weight": ("res-down",8192,260),
    "blk.0.hc_attn_up.weight": ("res-up",256,8192),
    "blk.0.ffn_up_shexp.weight": ("shared-up",2048,512),
    "blk.0.ffn_down_shexp.weight": ("shared-down",512,2048),
    **SHAPES,
}
PROBES = {"res-down":7,"res-up":3,"shared-up":14,"shared-down":2,"gdn":14}
NARROW = [("gdn1",3),("gdn2",4),("qsa1",17),("qsa2",19),("gdn1",12)]
SEEDS = range(63,67)


def fingerprint(base, family):
    props = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert digest(Path(props["Path"]).read_bytes())==props["Hash"].lower()==BINARY[family]


def timings(family):
    for seed in SEEDS:
        base = Path("results",f"v63-{family}-{seed}")
        fingerprint(base,family)
        assert not base.with_suffix(".err").read_text(encoding="utf-8-sig").strip()
        rows = read(base.with_suffix(".csv"))
        assert all(int(r["seed"])==seed for r in rows)
        yield from rows


def summary(family, rows):
    times = defaultdict(list)
    residual = family=="residual"
    passes = 8 if residual else 12
    shapes = ([(k,b,n,m) for b in (256,240) for k,(_,n,m) in MATRICES.items()] if residual else
              [(k,b,2048,m) for k,m in [("gdn",12352),("qsa",9216)] for b in (1,2)])
    it = iter(rows)
    for seed in SEEDS:
        for key,b,n,m in shapes:
            for p in range(passes):
                direction = (seed+p)%2
                for arm in range(21)[::(-1 if direction else 1)]:
                    row = next(it)
                    assert row["key"]==key and int(row["batch" if residual else "width"])==b
                    if residual:
                        assert (int(row["n"]),int(row["m"]))==(n,m)
                    assert [int(row[c]) for c in ("seed","pass","arm","exact")]==[seed,p,arm,b*m]
                    assert 0<float(row["us"])<1e6
                    times[key,b,arm,seed,direction].append(float(row["us"]))
    assert next(it,None) is None and all(len(v)==passes//2 for v in times.values())
    for key,b,n,m in shapes:
        def pairs(a):
            return [median(times[key,b,a,s,d]) for s in SEEDS for d in (0,1)]
        ref = pairs(0)
        for arm in range(21):
            test = pairs(arm)
            gains = [100*(1-y/x) for x,y in zip(ref,test,strict=True)]
            yield dict(family=family,product=MATRICES[key][0] if residual else key,positions=b,arm=arm,
                       base_us=round(median(ref),4),arm_us=round(median(test),4),
                       median_gain=round(median(gains),4),min_gain=round(min(gains),4),
                       max_gain=round(max(gains),4),wins=sum(g>0 for g in gains),pairs=len(gains))


def captures():
    for key,(label,_,_) in MATRICES.items():
        if label in PROBES:
            pair = ["zipPositions","zippedPrompt"]
            yield "residual",label,key,PROBES[label],pair if label=="gdn" else ["staticPrompt"],pair
    for key,arm in NARROW:
        before = "jointPanel" if key.endswith("2") else "gdnInput" if key=="gdn1" else "qkvProjection"
        yield "input",f"input-{key}-{arm}",key,arm,[before],["narrowInput" if arm<=8 else "subwarpInput"]


def labels():
    for family,label,key,arm,before,after in captures():
        for path,kernels in (("control",before),("candidate",after)):
            for kernel in kernels:
                yield dict(family=family,label=label,arm=str(arm),path=path,kernel=kernel)


def profile():
    info = iter(labels())
    for family,label,key,arm,before,after in captures():
        base = Path("profiles",f"v63-{label}")
        fingerprint(base,family)
        assert json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))==["63",key,str(arm)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len(rows)==len(before+after)
        assert len(set(r["Process ID"] for r in rows))==1
        for row in rows:
            desc = next(info)
            assert desc["kernel"] in row["Kernel Name"] and row["CC"]=="8.6"
            yield dict(**desc,grid=row["Grid Size"],block=row["Block Size"],
                       **{k:row[name].replace(",","") for k,name in COUNTERS.items()})


def report():
    return [r for f in BINARY for r in summary(f,read(B/f"v63-{f}.csv"))]


def check():
    results = report()
    assert [{k:str(v) for k,v in r.items()} for r in results]==read(B/"v63-tiles.csv")
    for f in BINARY:
        data = read(B/f"v63-{f}.csv")
        print(f,"rows",len(data),"candidate exact floats",
              sum(int(r["exact"]) for r in data if r["pass"]=="0" and r["arm"]!="0"))
    for r in results:
        label,b,a = r["product"],r["positions"],r["arm"]
        if (b>=240 and a==PROBES.get(label)) or (label+str(b),a) in NARROW:
            print(label,b,a,"median, worst percent saved",r["median_gain"],r["min_gain"])
    for row,desc in zip(read(B/"v63-compute.csv"),labels(),strict=True):
        assert all(row[k]==v for k,v in desc.items())
        assert all(float(row[k])>=0 for k in COUNTERS)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        for name in BINARY:
            save(name,list(timings(name)))
        save("tiles",report())
        save("compute",list(profile()))
    else:
        assert len(sys.argv)==1
    check()
