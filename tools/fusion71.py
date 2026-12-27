"""Validate four-chunk scheduling, activated panels and complete routed down outputs."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read
from window64 import LAYERS
from zip60 import COUNTERS

BINARY = "bb5509b4bd48a952bf4a674f3456c0b77b8f4bd09ce56f5dc2d449463b8614c4"
SEEDS = (71,72)
STARTS = (0,68864,132352,176128,191232,-1,-2,-3,-4,-5)
PROFILES = ((4,3),(5,3))


def save(name, rows):
    with (B/f"v71-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(base):
    item = json.loads(base.with_suffix(".hash").read_bytes())
    assert digest(Path(item["Path"]).read_bytes())==item["Hash"].lower()==BINARY


def measurements():
    for seed in SEEDS:
        base = Path(f"results/v71-fusion-{seed}")
        fingerprint(base)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summary(table):
    rows = iter(table)
    samples = defaultdict(list)
    shapes = {}
    for seed in SEEDS:
        for layer in LAYERS:
            bits = 4 if layer<24 else 5
            for start in STARTS:
                for p in range(12) if start>=0 else [-1]:
                    reverse = (p+seed)%2
                    for i in range(4):
                        arm = ((3-i if reverse else i)+(p+1)//2+seed)%4 if p>=0 else i
                        r = next(rows)
                        assert [int(r[k]) for k in ("seed","layer","bits","start","pass","arm",
                                                    "activation","output")]==[
                            seed,layer,bits,start,p,arm,4194304,16777216]
                        regular,tails,down = (int(r[k]) for k in ("regular","tails","down"))
                        assert 0<regular<=1120 and 0<=tails<=256 and regular+tails<=1248 and down in (5,6)
                        assert shapes.setdefault((layer,start),(regular,tails,down))==(regular,tails,down)
                        us = float(r["us"])
                        if start>=0:
                            assert 0<us<1e6
                            samples[bits,seed,layer,start,reverse,arm].append(us)
                        else:
                            assert us==0 and (regular,tails)=={
                                -1:(1024,0),-2:(1024,0),-3:(992,256),-4:(1120,0),-5:(1120,0)}[start]
    assert next(rows,None) is None
    for bits in (4,5):
        for arm in (1,2,3):
            paired = []
            for key,test in samples.items():
                if key[0]==bits and key[-1]==arm:
                    control = samples[(*key[:-1],0)]
                    assert len(control)==len(test)==6
                    paired.append((median(control),median(test)))
            assert len(paired)==40*len(SEEDS)
            diffs = [(b/a-1)*100 for a,b in paired]
            yield dict(bits=bits,arm=arm,pairs=len(paired),wins=sum(v<0 for v in diffs),
                       control_us=round(median(a for a,b in paired),4),
                       test_us=round(median(b for a,b in paired),4),
                       median_change_pct=round(median(diffs),3),
                       min_change_pct=round(min(diffs),3),max_change_pct=round(max(diffs),3))


def launches(bits,arm):
    tail = "matrixExpert" if bits==4 else "routedTile"
    for group in (0,arm):
        if group&1:
            yield group,"compact"
        yield group,"stageGate"
        if bits==5 or group>=2:
            yield group,"stageGate"
        if group>=2:
            for _ in range(3):
                yield group,"panelProjection"
        else:
            long = "routedTile" if not group else "panelProjection"
            for name in [long,long,tail]*2+["activateDown"]:
                yield group,name


def counters():
    for bits,arm in PROFILES:
        base = Path(f"profiles/v71-fusion-{bits}-{arm}")
        fingerprint(base)
        assert json.loads(base.with_suffix(".args").read_bytes())==["71",str(bits),str(arm)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for i,((group,name),r) in enumerate(zip(launches(bits,arm),rows,strict=True)):
            assert name in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(bits=bits,arm=arm,group=group,index=i,kernel=name,
                       grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in COUNTERS.items()})



def instruction_pairs():
    from basalt70 import functions, instructions
    from session69 import BINARY as prior_hash
    from session71 import BINARY as live_hash, NATIVE
    prior = Path("build/route69/spec150.exe")
    probe = Path("build/fusion71/fusion_window.exe")
    assert digest(prior.read_bytes())==prior_hash and digest(NATIVE.read_bytes())==live_hash
    assert digest(probe.read_bytes())==BINARY
    names = functions(NATIVE)
    for kind,file,filters in [
            ("control",prior,("routedTile","matrixExpert","zippedPrompt","activateDown","stageGate")),
            ("fusion",probe,("fusion_window",))]:
        selected = [name for name in names if any(part in name for part in filters)]
        original = instructions(file,selected)
        live = instructions(NATIVE,selected)
        for name in sorted(original):
            yield dict(group=kind,symbol=name,original_inst=original[name][0],live_inst=live[name][0],
                       original_sha256=original[name][1],live_sha256=live[name][1])


def export():
    save("instructions",list(instruction_pairs()))
    records = list(measurements())
    save("fusion",records)
    save("fusion-summary",list(summary(records)))
    save("compute",list(counters()))
    for bits in (4,5):
        log = Path(f"results/v71-mem-fusion{bits}.log").read_text(encoding="utf-8-sig")
        assert "ERROR SUMMARY: 0 errors" in log


def check():
    by_kind = read(B/"v71-instructions.csv")
    assert len({r["symbol"] for r in by_kind})==len(by_kind)==67
    for group,total in (("control",60),("fusion",7)):
        rows = [r for r in by_kind if r["group"]==group]
        assert len(rows)==total
        for r in rows:
            assert 0<int(r["original_inst"])==int(r["live_inst"])
            assert len(r["original_sha256"])==64 and r["original_sha256"]==r["live_sha256"]
    expected = list(summary(read(B/"v71-fusion.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in expected]==read(B/"v71-fusion-summary.csv")
    for r in expected:
        print(r["bits"],r["arm"],r["wins"],r["median_change_pct"])
    rows = iter(read(B/"v71-compute.csv"))
    for bits,arm in PROFILES:
        for i,(group,name) in enumerate(launches(bits,arm)):
            row = next(rows)
            assert [int(row[k]) for k in ("bits","arm","group","index")]==[bits,arm,group,i]
            assert row["kernel"]==name and int(row["elapsed_ns"])>0
            assert all(float(row[k])>=0 for k in COUNTERS)
    assert next(rows,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export()
    else:
        assert len(sys.argv)==1
    check()
