"""Audit loaded machine code and balanced, independent review gate replays."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from capture170 import cases, samples
from opening58 import B, digest, read
from order92 import FIELDS, SQUARE
from strip73 import identity
from tiles94 import save

EXE = Path("build/gate170/replay_gate.exe")
SHA = "98d318935edf57a49c48f1f726ee4f73afe62a19aaede3127ddddb2cf03e5830"
PROFILE = Path("profiles/v170-gate")
MODES = ("forward","reverse")
NS = ("","cg","cs","bypass")


def controls():
    singles = ("Li12ELi128ELi8ELi4ELi20E","Li13ELi128ELi8ELi8ELi18E")
    return {r["symbol"]:r for r in read(B/"v161-instructions.csv")
            if ("singleGate" in r["symbol"] and any(s in r["symbol"] for s in singles))
            or ("tiledGate" in r["symbol"] and "ELb0ELb1ELb0E" in r["symbol"])}


def code():
    assert digest(EXE.read_bytes())==SHA
    prior = controls()
    names = [n for n in functions(EXE) if n in prior or
             (n.startswith("_ZN") and ("singleGateI" in n or "tiledGateI" in n))]
    return [dict(symbol=k,count=v[0],sha256=v[1]) for k,v in sorted(instructions(EXE,names).items())]


def check_code(rows):
    prior = controls()
    assert len(prior)==4 and len(rows)==16
    assert {r["symbol"]:r for r in rows if r["symbol"] in prior}==prior
    assert len({r["sha256"] for r in rows})==16
    for prefix in NS[1:]:
        assert sum(r["symbol"].startswith(f"_ZN{len(prefix)}{prefix}") for r in rows)==4


def counters():
    identity(PROFILE,SHA)
    assert json.loads(PROFILE.with_suffix(".args").read_bytes())=="profile"
    units,*rows = read(Path(str(PROFILE)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
    assert len(rows)==16
    for i,r in enumerate(rows):
        w,arm,gate = i//8+1,i//2%4,i%2
        symbol = r["Kernel Name"]
        assert ("singleGate" if w==1 else "tiledGate") in symbol
        assert ("<12," if gate==0 else "<13,") in symbol and r["CC"]=="8.6"
        assert symbol.startswith("void "+(NS[arm]+"::" if arm else "")+("singleGate" if w==1 else "tiledGate"))
        yield dict(width=w,arm=arm,gate=(589824,720896)[gate],grid=r["Grid Size"],block=r["Block Size"],
                   **{k:r[v].replace(",","") for k,v in FIELDS.items()})


def verify_inputs():
    assert list({k:str(v) for k,v in r.items()} for r in samples())==read(B/"v170-samples.csv")


def export():
    verify_inputs()
    assert "ERROR SUMMARY: 0 errors" in Path("results/v170-memcheck.log").read_text()
    save(170,"instructions",code())
    rows = []
    for mode in MODES:
        base = Path(f"results/v170-{mode}")
        identity(base,SHA)
        assert not base.with_suffix(".err").read_bytes().strip()
        rows.extend(read(base.with_suffix(".csv")))
    save(170,"events",rows)
    save(170,"compute",list(counters()))
    save(170,"replay",[dict(sha256=SHA,bytes=EXE.stat().st_size)])


def check():
    check_code(read(B/"v170-instructions.csv"))
    binary, = read(B/"v170-replay.csv")
    assert binary["sha256"]==SHA
    rows = read(B/"v170-compute.csv")
    assert len(rows)==16
    for i,r in enumerate(rows):
        assert (int(r["width"]),int(r["arm"]),int(r["gate"]))==(1+i//8,i//2%4,(589824,720896)[i%2])
        assert r["block"]=="(128, 1, 1)" and r["grid"]==str((1152,1,1) if i<8 else (128,17+i%2,1))
        assert float(r["elapsed_ns"])>0 and float(r["dram_read"])>0
        assert int(r["registers"])==64 and int(r["local_ld"])==int(r["local_st"])==0
    events = iter(read(B/"v170-events.csv"))
    times = defaultdict(list)
    for mode in MODES:
        starts = list(cases())
        for t,w,s in starts if mode=="forward" else reversed(starts):
            for p in range(-4,16):
                for j in range(4):
                    r = next(events)
                    arm = SQUARE[p%4][j if mode=="forward" else 3-j]
                    assert mode==r["mode"]
                    assert (t,w,s,p,j,arm,6)==tuple(int(r[k]) for k in ("turn","width","step","pass","order","arm","reps"))
                    ms = float(r["ms"])/6
                    assert 0<ms<100
                    if p>=0:
                        times[mode,t,w,arm].append(ms)
    assert next(events,None) is None
    for mode in MODES:
        for w in (1,2):
            def arm_times(a):
                return [median(times[mode,t,w,a]) for t in range(4)]
            base = arm_times(0)
            print(mode,w,"control mean of medians",round(sum(base)/4,6),"ms")
            for arm in range(1,4):
                test = arm_times(arm)
                changes = [100*(b/a-1) for a,b in zip(base,test)]
                print(" ",arm,round(100*(sum(test)/sum(base)-1),3),"% by turn",*(round(v,2) for v in changes))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["verify"],["export"]):
        raise SystemExit("Use assertions. Verification and export need private capture data.")
    if sys.argv[1:]==["verify"]:
        check_code([{k:str(v) for k,v in r.items()} for r in code()])
        verify_inputs()
    else:
        if sys.argv[1:]:
            export()
        check()
