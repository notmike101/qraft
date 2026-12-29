"""Check real narrow projection outputs, balanced launch orders and cache traffic."""
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions,instructions
from capture158 import LAYERS
from issue90 import FIELDS
from opening58 import B,digest,read
from probe158 import check_samples, check_isa, exact, CONFIG
from tiles94 import save

EXE = Path("build/stream160b/stream_narrow.exe")
SHA = "13f82414606642aa2fa78bcf7f8d3594ed7b7a14f0b321c2ea69cb569cfa2e95"
ORDERS = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
SHAPES = ((1,0),(2,0),(2,1))


def fingerprint():
    check_samples()
    assert digest(EXE.read_bytes())==SHA
    orig = check_isa()
    keys = sorted(k for k in functions(EXE) if k in orig or "streamGdnI" in k or "streamPairI" in k)
    assert len(keys)==13
    data = instructions(EXE,keys)
    assert all(data[k][1]==v for k,v in orig.items())
    save(160,"instructions",[dict(symbol=k,count=c,sha256=h) for k,(c,h) in data.items()])


def plan():
    for reverse in (0,1):
        for width,qsa in (SHAPES[::-1] if reverse else SHAPES):
            for run in range(24):
                order = ORDERS[run%4]
                for j,arm in enumerate(order[::-1] if reverse else order):
                    yield reverse,width,qsa,run,j,arm


def records():
    expected = [s for group in zip(*(exact(a) for a in range(4)),strict=True) for s in group]
    for order in (1,2):
        path = Path(f"results/v160-order{order}")
        assert json.loads(path.with_suffix(".hash").read_bytes())["Hash"].lower()==SHA
        lines = path.with_suffix(".log").read_text().splitlines()
        assert lines[:len(expected)]==expected
        for line in lines[len(expected):]:
            key,rev,width,qsa,i,j,arm,ms = line.split(",")
            assert key=="event" and int(rev)==order-1
            yield dict(reverse=rev,width=width,qsa=qsa,run=i,position=j,arm=arm,ms=ms)


def summarize(rows):
    for row,case in zip(rows,plan(),strict=True):
        assert tuple(int(row[k]) for k in ("reverse","width","qsa","run","position","arm"))==case
        assert float(row["ms"])>0
    for rev in (0,1):
        for w,q in SHAPES:
            selected = [r for r in rows if (int(r["reverse"]),int(r["width"]),int(r["qsa"]))==(rev,w,q)]
            def values(arm):
                return [float(r["ms"])*1000/384 for r in selected if int(r["arm"])==arm]
            ref = values(0)
            for arm in range(1,4):
                test = values(arm)
                pairs = [100*(1-b/a) for a,b in zip(ref,test,strict=True)]
                assert len(pairs)==24
                yield dict(reverse=rev,width=w,qsa=q,arm=arm,base_us=round(median(ref),5),
                           test_us=round(median(test),5),saved_pct=round(median(pairs),5),
                           worst_pct=round(min(pairs),5),best_pct=round(max(pairs),5),
                           wins=sum(x>0 for x in pairs))


def profiles():
    for arm in range(4):
        base = Path(f"profiles/v160-narrow-{arm}")
        assert json.loads(base.with_suffix(".hash").read_bytes())["Hash"].lower()==SHA
        units,*raw = read(Path(str(base)+"-raw.csv"))
        assert units[FIELDS["elapsed_ns"]]=="ns" and len({r["Process ID"] for r in raw})==1
        for (l,w),r in zip(((l,w) for l in LAYERS for w in (1,2)),raw,strict=True):
            q = int(l%4==3)
            name,grid,block = CONFIG[w,bool(q)]
            if arm and (w,q) in SHAPES:
                name = f"streamGdn<{arm}>" if w==1 else f"streamPair<{arm}, {q}>"
            assert name in r["Kernel Name"],r["Kernel Name"]
            assert r["CC"]=="8.6" and r["Process Name"]==EXE.name
            assert r["Grid Size"]==str((grid,1,1)) and r["Block Size"]==str((block,1,1))
            yield dict(arm=arm,turn=0,layer=l,width=w,kernel=name,
                       **{k:r[v].replace(",","") for k,v in FIELDS.items()})


def counters():
    rows = read(B/"v160-compute.csv")
    for arm in range(4):
        group = [r for r in rows if int(r["arm"])==arm]
        for r,old in zip(group,read(B/"v158-compute.csv"),strict=True):
            assert all(r[k]==old[k] for k in ("layer","turn","width"))
            assert int(r["local_ld"])==int(r["local_st"])==0
            if not arm or r["width"]=="1" and int(r["layer"])%4==3:
                assert all(r[k]==old[k] for k in ("kernel","inst","registers","global_ld"))
        for w,q in SHAPES:
            subset = [r for r in group if int(r["width"])==w and (int(r["layer"])%4==3)==q]
            def mid(k):
                return median(float(r[k]) for r in subset)
            print("arm width qsa L2 MB, DRAM MB, DRAM %, issue %, long %, regs",arm,w,q,
                  *(round(v,3) for v in (mid("l2_read")*32/1e6,mid("dram_read")/1e6,mid("dram_pct"),
                                         mid("issue_pct"),mid("long_scoreboard_pct"),mid("registers"))))


def check():
    hashes = {r["symbol"]:r["sha256"] for r in read(B/"v160-instructions.csv")}
    assert len(hashes)==13 and all(hashes[k]==v for k,v in check_isa().items())
    summary = list(summarize(read(B/"v160-events.csv")))
    assert read(B/"v160-summary.csv")==[{k:str(x) for k,x in r.items()} for r in summary]
    print("order width qsa policy, control/test us, median saving %, wins/24")
    for r in summary:
        print(*list(r.values())[:7],r["wins"])


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["isa"],["export"],["counters"]):
        raise SystemExit("Enable assertions. Export needs both private logs.")
    if sys.argv[1:]==["isa"]:
        fingerprint()
    else:
        if sys.argv[1:]:
            data = list(records())
            save(160,"events",data)
            save(160,"summary",list(summarize(data)))
        check()
        if sys.argv[1:]==["counters"]:
            save(160,"compute",list(profiles()))
        if sys.argv[1:]!=["export"]:
            counters()
