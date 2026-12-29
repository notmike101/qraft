"""Exact byte-one sign extension in the two folded residual projections."""
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from basalt70 import functions, instructions
from order92 import FIELDS
from mixer113 import counters, paired, samples
from opening58 import B, digest, read
from placement163 import control, WORDS
from tiles94 import save

VERSION = 188 if __name__=="__main__" and sys.argv[1:2]==["188"] else 187
EXE = Path("build/mixer187/byte_mixer.exe")
BINARY = "6f72fa9c6c37a700b887958ef162eb4401f863f13f8eadb63d7f91f62df7b233"
if VERSION==188:
    EXE = Path("build/mixer188/parity_mixer.exe")
    BINARY = "bcbfb68241eee63d94c8d68f41563accfb1076b9498e006578ebf335b770fcd6"
SEEDS = range(VERSION,VERSION+4)


def launches(version=VERSION):
    for arm in range(4):
        yield arm,0,"normalize"
        if version==187 or not arm:
            yield arm,1,"signedDown" if arm&1 else "downActivated"
            yield arm,2,"signedUp" if arm&2 else "upCombined"
        elif arm==1:
            yield arm,1,"signedDown"
            yield arm,2,"signedUp"
        else:
            yield arm,1,"parityDown"
            yield arm,2,f"parityUp<{arm-2}>"


def machine():
    assert digest(EXE.read_bytes())==BINARY
    names = set(control())|{n for n in functions(EXE) if any(tag in n for tag in ("signedUp","signedDown","parityDown","parityUp"))}
    for name,(count,sha) in sorted(instructions(EXE,sorted(names)).items()):
        text = subprocess.check_output(["cuobjdump","-sass","-fun",name,EXE],text=True)
        # Count conversion opcodes and their immediate operands, ignoring comments.
        ops = "\n".join(s.split(";")[0] for s in text.splitlines() if ";" in s)
        yield dict(symbol=name,count=count,sha256=sha,
                   prmt9910=len(re.findall(r"\bPRMT .*?0x9910,",ops)),
                   prmt9991=len(re.findall(r"\bPRMT .*?0x9991,",ops)),
                   shift8=len(re.findall(r"\bSHF\.R\.S32\.HI .*?0x8,",ops)),
                   i2fs16=ops.count("I2F.S16"),i2fs8=ops.count("I2F.S8"),
                   i2f32=ops.count("I2FP.F32.S32"),ffma=len(re.findall(r"\bFFMA\b",ops)))


def audit():
    old = control()
    rows = read(B/f"v{VERSION}-instructions.csv")
    assert len(old)==3 and len(rows)==len({r["symbol"] for r in rows})==(5 if VERSION==187 else 8)
    for name,prior in old.items():
        row, = [r for r in rows if r["symbol"]==name]
        assert all(row[k]==v for k,v in prior.items())
    if VERSION==188:
        # Both original and signed reference kernels must be identical to v187.
        for ref in read(B/"v187-instructions.csv"):
            assert ref in rows
        for n in ("parityDown","parityUpILb0","parityUpILb1"):
            test, = [r for r in rows if n in r["symbol"]]
            assert test["prmt9991"]==test["i2f32"]=="8" and test["shift8"]=="0"
            assert test["ffma"]==("270" if n=="parityDown" else "537")
        for batch in (256,240):
            for col in range(256):
                remap = [p ^ ((col&28)>>2) ^ ((col&30)>>1) for p in range(batch)]
                assert sorted(remap)==list(range(batch))
                assert all(p//16==q//16 for p,q in enumerate(remap))
    for stage in (1,2):
        names = [n for a,i,n in launches(187) if i==stage and a in (0,3)]
        base,test = [next(r for r in rows if n in r["symbol"]) for n in names]
        for row in (base,test):
            assert int(row["count"])>0 and len(row["sha256"])==64
            print(row["symbol"],row["count"],"PRMT 9910 / 9991, shift8, S16, S8, S32, FFMA",
                  *(row[k] for k in ("prmt9910","prmt9991","shift8","i2fs16","i2fs8","i2f32","ffma")))
        assert base["prmt9910"]==test["prmt9991"]=="8"
        assert test["prmt9910"]==base["prmt9991"]=="0"
        assert int(base["shift8"])-int(test["shift8"])==8
        assert base["i2fs16"]==test["i2f32"]=="8" and base["i2f32"]==test["i2fs16"]=="0"
        assert base["ffma"]==test["ffma"] and base["i2fs8"]==test["i2fs8"]=="24"


def check():
    audit()
    pairs = list(paired(read(B/f"v{VERSION}-mixer.csv"),SEEDS,WORDS))
    assert [{k:str(v) for k,v in r.items()} for r in pairs]==read(B/f"v{VERSION}-summary.csv")
    for b in (256,240):
        for arm in (1,2,3):
            group = [r for r in pairs if r["arm"]==arm and r["batch"]==b]
            changes = [r["change_pct"] for r in group]
            assert len(changes)==8
            print(b,arm,"wins",sum(p<0 for p in changes),"min/median/max",
                  *(round(f(changes),3) for f in (min,median,max)),"order medians",
                  *(round(median(r["change_pct"] for r in group if r["reverse"]==o),3) for o in (0,1)),
                  "median us",round(1000*median(r["test_ms"]-r["control_ms"] for r in group),4))
        if VERSION==188:
            lookup = {(r["seed"],r["reverse"]):r["test_ms"] for r in pairs if r["arm"]==1 and r["batch"]==b}
            for arm in (2,3):
                delta = [100*(r["test_ms"]/lookup[r["seed"],r["reverse"]]-1) for r in pairs
                         if r["arm"]==arm and r["batch"]==b]
                print(b,arm,"vs signed wins",sum(v<0 for v in delta),"min/median/max",min(delta),median(delta),max(delta))
    for (arm,i,name),r in zip(launches(),read(B/f"v{VERSION}-compute.csv"),strict=True):
        assert (arm,i,name)==(int(r["arm"]),int(r["index"]),r["kernel"])
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
        assert r["grid"]==str(((256,1,1),(1,32,17),(512,16,1))[i])
        assert r["block"]==str((256 if i==0 else 128,1,1))
        if i:
            print(arm,name,"ns, inst, registers, local loads/stores, issue, long scoreboard",
                  *(r[k] for k in ("elapsed_ns","inst","registers","local_ld","local_st","issue_pct","long_scoreboard_pct")))


if __name__=="__main__":
    args = sys.argv[2:] if VERSION==188 else sys.argv[1:]
    if not __debug__ or args not in ([],["isa"],["export"]):
        raise SystemExit("Run with assertions. isa and export require the original build.")
    if args:
        save(VERSION,"instructions",list(machine()))
        if args==["isa"]:
            audit()
            raise SystemExit
        assert "ERROR SUMMARY: 0 errors" in Path(f"results/v{VERSION}-memcheck.log").read_text()
        data = list(samples(SEEDS,VERSION,BINARY))
        save(VERSION,"mixer",data)
        save(VERSION,"summary",list(paired(data,SEEDS,WORDS)))
        compute = list(counters(VERSION,BINARY,launches))
        for row,raw in zip(compute,read(Path(f"profiles/v{VERSION}-mixer-raw.csv"))[1:],strict=True):
            row.update({k:raw[v].replace(",","") for k,v in FIELDS.items() if k not in row})
        save(VERSION,"compute",compute)
    check()
