"""Test shared expert packing across full routed and shared strips."""
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from linked184 import reference, summary
from opening58 import B, digest, read
from order92 import FIELDS
from strip146 import launches, raw
from strip73 import identity
from tiles94 import save

EXE = Path("build/mixer190/shared_strip.exe")
BINARY = "ca8955959003fd6e286e426ac0976053510ce9e59eea3f8fb8a00004eb5fb93c"
SEEDS = (190,191)


def controls():
    old = reference()
    assert len(old)==19
    for v,starts in (
        (147,("_Z4gemvILi0E","_Z6swiglu","_Z8weighted","_Z12zipPositionsILi4ELi2048ELi2048E",
              "_Z12zipPositionsILi4ELi512ELi512E","_Z12zippedPromptILi2048ELi4ELi4ELi16ELi4ELi3ELb0ELi128ELb0E",
              "_Z12zippedPromptILi512ELi4ELi4ELi16ELi4ELi3ELb0ELi128ELb1E")),
        (179,("_ZN11prompt_fold4packILi2048ELi2048ELi4E","_ZN11signed_fold10signedFoldILi2048ELi4E"))):
        selected = [r for r in read(B/f"v{v}-instructions.csv") if r["symbol"].startswith(starts)]
        assert len(selected)==len(starts)
        old.update({r["symbol"]:r for r in selected})
    assert len(old)==28
    return old


def machine():
    assert digest(EXE.read_bytes())==BINARY
    names = list(controls())+[s for s in functions(EXE) if "activatePack" in s]
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def audit():
    ref = controls()
    data = read(B/"v190-instructions.csv")
    assert len(data)==len(set(r["symbol"] for r in data))==29
    for r in data:
        name = r["symbol"]
        if name in ref:
            assert ref.pop(name)==r,name
        else:
            assert "activatePack" in name and int(r["count"])>0 and len(r["sha256"])==64
    assert not ref


def samples():
    route, = [r for r in read(B/"v147-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        path = Path(f"results/v190-strip-{seed}")
        identity(path,BINARY)
        assert not path.with_suffix(".err").read_bytes().strip()
        yield from read(path.with_suffix(".csv"))


def result():
    audit()
    stats = list(summary(read(B/"v190-strip.csv"),SEEDS))
    assert len(stats)==480 and [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v190-summary.csv")
    for arm in (1,2):
        for gate in (4,5):
            group = [r for r in stats if r["gate"]==gate and r["arm"]==arm]
            both = [r for r in group if r["candidate_first"]==-1]
            d = [r["change_pct"] for r in both]
            win = [{(r["layer"],r["start"]) for r in both if r["seed"]==s and r["change_pct"]<0} for s in SEEDS]
            print(arm,gate,"wins",sum(v<0 for v in d),"both",len(win[0]&win[1]),"min/median/max",
                  *(round(f(d),4) for f in (min,median,max)),"order",
                  *(round(median(r["change_pct"] for r in group if r["candidate_first"]==o),4) for o in (0,1)),
                  "seed",*(round(median(r["change_pct"] for r in both if r["seed"]==s),4) for s in SEEDS))

def sequence(bits):
    for arm in range(3):
        for ref in launches(bits):
            if ref["arm"]!=8:
                continue
            yield dict(ref,arm=arm)
            if ref["index"]!=11:
                continue
            extra = [
                ("void gemv<0>",1,2048,1,128),
                ("void prompt_fold::pack<2048, 2048, 4>" if arm else "void zipPositions<4, 2048, 2048>",8,512,1,256),
            ]
            product = ("void signed_fold::signedFold<2048, 4>" if arm else
                       "void zippedPrompt<2048, 4, 4, 16, 4, 3, 0, 128, 0>")
            extra.extend([(product,8,128,4,128)]*2)
            if arm==2:
                extra.append(("shared_strip::activatePack",2,512,1,256))
            else:
                extra.extend([("swiglu",4096,1,1,256),("void zipPositions<4, 512, 512>",2,512,1,256)])
            extra.extend([("void zippedPrompt<512, 4, 4, 16, 4, 3, 0, 128, 1>",4,128,32,128),
                          ("weighted",8,2048,1,256)])
            for i,(name,x,y,z,threads) in enumerate(extra,12):
                yield dict(ref,arm=arm,index=i,kernel=name,grid=str((x,y,z)),block=str((threads,1,1)))


def counters():
    for bits,layer in ((4,2),(5,25)):
        mem = Path(f"results/v190-memcheck-{bits}")
        identity(mem,BINARY)
        log = mem.with_suffix(".log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in range(3):
            assert f"190,{layer},{bits},{bits+1},130816,100663296,-1,{arm},{arm},0.000000" in log
        data = raw(EXE,BINARY,Path(f"profiles/v190-strip-{bits}"),["190",str(bits)])
        for spec,row in zip(sequence(bits),data,strict=True):
            assert all(row[k]==spec[k] for k in ("kernel","grid","block")),(spec,row)
            yield dict(**spec,**{k:row[k] for k in FIELDS})


def profile():
    rows = iter(read(B/"v190-compute.csv"))
    for bits in (4,5):
        runs = [[],[],[]]
        for ref in sequence(bits):
            row = next(rows)
            assert all(row[k]==str(v) for k,v in ref.items())
            assert int(row["elapsed_ns"])>0 and all(float(row[k])>=0 for k in FIELDS)
            if ref["index"]>=12:
                runs[ref["arm"]].append(row)
        for arm,run in enumerate(runs):
            products = [r for r in run if int(r["index"]) in (14,15)]
            act = [r for r in run if 16<=int(r["index"])<18-int(arm==2)]
            assert len(products)==6 and len(act)==(3 if arm==2 else 6)
            print(bits,arm,"gate/up ns, instructions, registers, local ld+st",
                  *(sum(int(r[k]) for r in products) for k in ("elapsed_ns","inst")),
                  sorted(set(int(r["registers"]) for r in products)),
                  sum(int(r[k]) for r in products for k in ("local_ld","local_st")))
            print("activation ns, global ld/st sectors, total shared stage ns",
                  *(sum(int(r[k]) for r in act) for k in ("elapsed_ns","global_ld","global_st")),
                  sum(int(r["elapsed_ns"]) for r in run))
    assert next(rows,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires the original samples, executable and profiles.")
    if sys.argv[1:]:
        code = list(machine())
        rows = list(samples())
        stats = list(summary(rows,SEEDS))
        metrics = list(counters())
        for kind,data in (("instructions",code),("strip",rows),("summary",stats),("compute",metrics)):
            save(190,kind,data)
    result()
    profile()
