"""Recheck the affine Q4_K and Q5_K prompt experiments. No model or GPU needed by default."""
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median
import sys

from opening58 import B, digest, read
from replay62 import save
from zip60 import COUNTERS

BINARY = "a910b48d8564de2bded278ddff9421e0e83b9d349050a7c8e88039b0f0edead0"
TAGS = ("a","b")
SAMPLES = ((4,11),(4,13),(5,11),(5,13))


def fingerprint(base):
    props = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert digest(Path(props["Path"]).read_bytes())==props["Hash"].lower()==BINARY


def timings(tag):
    base = Path("results",f"v62-affine-{tag}")
    fingerprint(base)
    assert not base.with_suffix(".err").read_text(encoding="utf-8-sig").strip()
    lines = iter(base.with_suffix(".log").read_text(encoding="utf-8-sig").splitlines())
    for bits,layer,role in ((4,0,"gate"),(5,25,"up")):
        for seed in (22,107,62,83):
            for b in (240,256):
                label = f"layer={layer} role={role} seed={seed} batch={b}"
                assert next(lines)==f"exact {label} count={b*4096}"
                for p in range(8):
                    for a in range(17)[::(-1 if p%2 else 1)]:
                        match = re.fullmatch(f"timing {label} pass={p} arm={a} us=([0-9.]+)",next(lines))
                        assert match
                        yield dict(tag=tag,bits=bits,layer=layer,role=role,seed=seed,batch=b,
                                   exact_floats=b*4096,step=p,arm=a,us=match[1])
    assert not list(lines)


def profile(bits,arm):
    base = Path("profiles",f"v62-affine-{bits}-{arm}")
    fingerprint(base)
    assert json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))==[str(bits),str(arm)]
    units,*rows = read(Path(str(base)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len(rows)==4
    assert len(set(r["Process ID"] for r in rows))==1
    for i,row in enumerate(rows):
        kernel = ("routedTile" if bits==4 and i==0 else
                  "matrixExpert" if i<2 or (i==3 and arm in (13,14)) or (i==2 and arm>=15) else "affineGate")
        assert kernel+"<" in row["Kernel Name"] and row["CC"]=="8.6"
        yield dict(bits=bits,arm=arm,path="control" if i<2 else "candidate",
                   routes="1-4" if i%2 else "5-8",kernel=kernel,grid=row["Grid Size"],block=row["Block Size"],
                   **{k:row[name].replace(",","") for k,name in COUNTERS.items()})


def summary(rows, tags):
    times = defaultdict(list)
    assert len(rows)==len(tags)*2*4*2*8*17
    for row in rows:
        bits,seed,b,p,a = [int(row[k]) for k in ("bits","seed","batch","step","arm")]
        assert bits in (4,5) and (int(row["layer"]),row["role"])==((0,"gate") if bits==4 else (25,"up"))
        assert seed in (22,107,62,83) and b in (240,256) and row["tag"] in tags
        assert int(row["exact_floats"])==b*4096 and float(row["us"])>0
        group = times[bits,b,a,row["tag"],seed]
        assert len(group)==p and 0<=a<17
        group.append(float(row["us"]))
    assert len(times)==len(tags)*2*4*2*17 and all(len(v)==8 for v in times.values())
    for bits in (4,5):
        for b in (240,256):
            def medians(a):
                return [median(times[bits,b,a,t,s]) for t in tags for s in (22,107,62,83)]
            control = medians(0)
            for a in range(17):
                data = medians(a)
                change = [100*(1-y/x) for x,y in zip(control,data,strict=True)]
                yield dict(bits=bits,batch=b,arm=a,base_us=round(median(control),4),
                           arm_us=round(median(data),4),median_gain=round(median(change),4),
                           min_gain=round(min(change),4),max_gain=round(max(change),4),
                           wins=sum(t>0 for t in change),pairs=len(change))


def check():
    table = read(B/"v62-affine.csv")
    result = list(summary(table,TAGS))
    assert result==[{k:(float(v) if "." in v else int(v)) for k,v in r.items()}
                   for r in read(B/"v62-affine-summary.csv")]
    print("verified FP32 outputs",sum(int(r["exact_floats"]) for r in table if r["step"]=="0"))
    for bits in (4,5):
        for b in (240,256):
            choices = [r for r in result if (r["bits"],r["batch"])==(bits,b)]
            print(bits,b,"arm, savings %, worst %, wins",[(r["arm"],round(r["median_gain"],2),
                  round(r["min_gain"],2),r["wins"]) for r in sorted(choices,key=lambda r:-r["median_gain"])[:5]])
    counters = read(B/"v62-affine-compute.csv")
    assert len(counters)==4*len(SAMPLES)
    for bits,arm in SAMPLES:
        rows = [r for r in counters if (int(r["bits"]),int(r["arm"]))==(bits,arm)]
        assert len(rows)==4
        for i,r in enumerate(rows):
            assert r["path"]==("control" if i<2 else "candidate")
            assert r["routes"]==("1-4" if i%2 else "5-8")
            assert r["block"]=="(128, 1, 1)" and int(r["elapsed_ns"])>0 and int(r["inst"])>0
            assert int(r["grid"].split(", ")[1])==(256 if i%2 else 352)
            print(bits,arm,r["kernel"],r["routes"],"instructions, registers, local load sectors, occupancy",
                  *(r[k] for k in ("inst","registers","local_ld","occupancy_pct")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = [row for t in TAGS for row in timings(t)]
        results = list(summary(data,TAGS))
        metrics = [row for q,a in SAMPLES for row in profile(q,a)]
        save("affine",data)
        save("affine-summary",results)
        save("affine-compute",metrics)
    else:
        assert len(sys.argv)==1
    check()
