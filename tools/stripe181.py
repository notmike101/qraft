"""Check gate row order, matched code, all timings and Nsight Compute counters."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from order92 import FIELDS
from strip73 import identity
from tiles94 import save

EXE = Path("build/parity179/striped_gate.exe")
FIRST = "92395a9d8370084367465111f9286c06023b1af8bb995ed3c7638385bbb5f714"
SHA = "022396cbad74410b3fc0dd3c7c976967a4f2da3da65d29193f7153a778c7dc1a"
PROFILE = Path("profiles/v181-isolated")
STRIPES = (128,4,16,64)
WIDTHS = (2,4,6,8)


def controls():
    return {r["symbol"]:r for r in read(B/"v179-instructions.csv")
            if "tiledGate" in r["symbol"] and ("ELb0ELb1ELb0E" in r["symbol"]
                                              or "ELb1ELb0ELb1E" in r["symbol"])}


def code(exe):
    prior = controls()
    names = [n for n in functions(exe) if n in prior or
             (n.startswith("_Z9tiledGate") and any(f"ELi{o}ELi8E" in n for o in (10,11,12)))]
    for k,(count,sha) in sorted(instructions(exe,names).items()):
        yield dict(symbol=k,count=count,sha256=sha)


def times():
    for run in range(4):
        base = Path(f"results/v181-stripe-{run}")
        if run<2:
            assert json.loads(base.with_suffix(".hash").read_bytes())["Hash"].lower()==FIRST
            assert digest(Path("build/striped-181-first.exe").read_bytes())==FIRST
        else:
            identity(base,SHA)
        for line in base.with_suffix(".txt").read_text().splitlines():
            if line.startswith("tiles "):
                yield dict(run=run,**dict(x.split("=") for x in line.split()[1:]))


def margins():
    for name,path,expected in (("run2",Path("results/v181-stripe-2.txt"),16),
                               ("run3",Path("results/v181-stripe-3.txt"),16),
                               ("compute",PROFILE.with_suffix(".log"),24)):
        values = [int(x.partition("=")[2]) for x in path.read_text().splitlines() if x.startswith("stripe_free=")]
        assert len(values)==expected,(name,len(values))
        for i,n in enumerate(values):
            yield dict(source=name,sample=i,free_bytes=n,sha256=SHA)


def counters():
    identity(PROFILE,SHA)
    units,*rows = read(Path(str(PROFILE)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
    assert len(rows)==16
    for i,r in enumerate(rows):
        w,arm,fmt = (2,8)[i//8],i%4,12+i//4%2
        assert r["CC"]=="8.6" and r["Kernel Name"].startswith(f"void tiledGate<{fmt},")
        yield dict(width=w,arm=arm,type=fmt,grid=r["Grid Size"],block=r["Block Size"],
                   **{k:r[v].replace(",","") for k,v in FIELDS.items()})


def check():
    machine = read(B/"v181-instructions.csv")
    prior = controls()
    assert len(prior)==4 and len(machine)==8 and len({r["symbol"] for r in machine})==8
    assert {r["symbol"]:r for r in machine if r["symbol"] in prior}==prior
    margins = read(B/"v181-margins.csv")
    assert [r["source"] for r in margins]==["run2"]*16+["run3"]*16+["compute"]*24
    assert all(r["sha256"]==SHA and int(r["free_bytes"])>=640*2**20 for r in margins)
    print("Minimum free MiB",min(int(r["free_bytes"]) for r in margins)/2**20)
    launches = read(B/"v181-compute.csv")
    assert len(launches)==16
    for i,r in enumerate(launches):
        w,arm,fmt = (2,8)[i//8],i%4,12+i//4%2
        assert (int(r["width"]),int(r["arm"]),int(r["type"]))==(w,arm,fmt)
        stripe = STRIPES[arm]
        y = 18 if w==2 and fmt==13 else 17*w//2
        assert r["grid"]==str((stripe,y,128//stripe)) and r["block"]=="(128, 1, 1)"
        assert int(r["elapsed_ns"])>0 and int(r["dram_read"])>0
    samples = read(B/"v181-times.csv")
    assert len(samples)==4*2*4*2*8*4
    table = defaultdict(list)
    sizes = {}
    for i,r in enumerate(samples):
        run,offset,w,fmt,p,arm,count = (int(r[k]) for k in ("run","offset","b","type","pass","arm","layers"))
        assert (run,offset,w,fmt,p,arm)==(i//512,(24,96)[i//256%2],WIDTHS[i//64%4],12+i//32%2,
                                          i//4%8,3-i%4 if i//4%2 else i%4)
        assert count==sizes.setdefault(fmt,count) and count>0 and float(r["us"])>0
        table[run,offset,w,fmt,arm].append(float(r["us"]))
    assert sum(sizes.values())==40
    for w in WIDTHS:
        for arm,stripe in enumerate(STRIPES[1:],1):
            ratios = []
            for run in (2,3):
                for offset in (24,96):
                    for fmt in (12,13):
                        key = run,offset,w,fmt
                        ratios.append(median(table[*key,arm])/median(table[*key,0]))
            print("width",w,"stripe",stripe,"wins",sum(x<1 for x in ratios),"/ 8, min median max %:",
                  *(round(100*(x-1),3) for x in (min(ratios),median(ratios),max(ratios))))
    # Scale only the measured exclusive width-eight time. This extrapolation
    # uses resident layers at two offsets, not the request's live miss pattern.
    for run in (2,3):
        for offset in (24,96):
            def cost(arm):
                return sum(n*median(table[run,offset,8,fmt,arm]) for fmt,n in sizes.items())
            fraction = 1-cost(3)/cost(0)
            gates = [r for r in read(B/"v180-kernels.csv") if r["width"]=="8" and r["kernel"]=="tiledGate"]
            print("estimated width-eight saving %, fixed ms, second reply ms, review ms:",
                  round(fraction*100,3),*(round(fraction*sum(int(r["exclusive_ns"]) for r in gates
                     if r["case"]==case and (turn is None or r["turn"]==turn))/1e6,3)
                     for case,turn in (("control",None),("control","1"),("review",None))))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the executable, logs and Compute report.")
    if sys.argv[1:]:
        assert digest(EXE.read_bytes())==SHA
        machine = list(code(EXE))
        assert machine==list(code(Path("build/striped-181-first.exe")))
        save(181,"instructions",machine)
        save(181,"times",list(times()))
        save(181,"margins",list(margins()))
        save(181,"compute",list(counters()))
    check()
