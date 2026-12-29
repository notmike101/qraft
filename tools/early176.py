"""Compare residual load placement with the unmodified v161 mixer."""
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from basalt70 import functions, instructions
from counters78 import METRICS
from mixer113 import counters, paired, samples
from opening58 import B, digest, read
from placement163 import control, WORDS
from tiles94 import save

VERSION = 176
EXE = Path("build/six173/early_mixer.exe")
BINARY = "1e960c3eaa9e53a712ab07d98d0c149bc7199b4adec6f7cbc129e90bc4501862"
SEEDS = range(VERSION,VERSION+4)


def launches():
    for arm in range(4):
        for index,name in enumerate(("normalize","downActivated",f"earlyUp<{arm}>" if arm else "upCombined")):
            yield arm,index,name


def code():
    assert digest(EXE.read_bytes())==BINARY
    names = sorted(set(control())|{n for n in functions(EXE) if "earlyUp" in n})
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def placement(rows):
    for arm in range(4):
        tag = f"earlyUpILi{arm}E" if arm else "upCombined"
        name, = [r["symbol"] for r in rows if tag in r["symbol"]]
        data = subprocess.check_output(["cuobjdump","-sass","-fun",name,EXE],text=True)
        def offsets(op):
            return [int(x,16)//16 for x in re.findall(r"/\*([0-9a-fA-F]+)\*/\s+(?:@\S+\s+)?"+op+r"\s",data)]
        barrier, = offsets(r"BAR\.SYNC\S*")
        store, = offsets(r"STG\.E")
        loads = offsets(r"LDG\.E(?:\.CONSTANT)?")
        # Eight scalar weight loads are unconditional. Only the two
        # consumer warps issue the four branch reads, predicated in the probes.
        assert len(loads)==12
        loads = offsets(r"@!P0\s+LDG\.E") if arm else loads[-4:]
        assert len(loads)==4 and "+0x8000]" in data and "+0x10000]" in data
        yield dict(arm=arm,**{f"read{i}":v for i,v in enumerate(loads)},barrier=barrier,store=store)


def audit():
    known = control()
    rows = read(B/f"v{VERSION}-instructions.csv")
    assert len(known)==3 and len(rows)==len({r["symbol"] for r in rows})==6
    for row in rows:
        if row["symbol"] in known:
            assert row==known.pop(row["symbol"])
        else:
            assert "earlyUp" in row["symbol"] and int(row["count"])>0 and len(row["sha256"])==64
    assert not known
    for arm,r in zip(range(4),read(B/f"v{VERSION}-schedule.csv"),strict=True):
        tag = f"earlyUpILi{arm}E" if arm else "upCombined"
        kernel, = [x for x in rows if tag in x["symbol"]]
        assert int(r["arm"])==arm
        loads = [int(r[f"read{i}"]) for i in range(4)]
        barrier,store = int(r["barrier"]),int(r["store"])
        assert 0<barrier<store<int(kernel["count"])
        assert loads==sorted(set(loads)) and 0<loads[0]<loads[-1]<store
        assert (loads[-1]<barrier if arm else loads[0]>barrier)
        print(arm,"residual loads",loads,"barrier",barrier,"store",store)


def check():
    audit()
    stats = list(paired(read(B/f"v{VERSION}-mixer.csv"),SEEDS,WORDS))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/f"v{VERSION}-summary.csv")
    products = [r for r in read(B/"v162-products.csv") if (r["inputs"],r["outputs"])==("256","8192")]
    assert sum(int(r["calls"]) for r in products)==60080
    print("Review up kernel summed seconds",sum(int(r["elapsed_ns"]) for r in products)/1e9)
    for b in (256,240):
        for arm in (1,2,3):
            group = [r for r in stats if r["arm"]==arm and r["batch"]==b]
            changes = [r["change_pct"] for r in group]
            assert len(changes)==8
            print(b,arm,"wins",sum(p<0 for p in changes),"min/median/max",
                  *(round(f(changes),3) for f in (min,median,max)),"order medians",
                  *(round(median(r["change_pct"] for r in group if r["reverse"]==o),3) for o in (0,1)))
    for (arm,i,name),r in zip(launches(),read(B/f"v{VERSION}-compute.csv"),strict=True):
        assert (arm,i,name)==(int(r["arm"]),int(r["index"]),r["kernel"])
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
        assert r["grid"]==str(((256,1,1),(1,32,17),(512,16,1))[i])
        assert r["block"]==str((256 if i==0 else 128,1,1))
        if i==2:
            print(arm,"up ns, inst, registers, local loads, DRAM read, L2 read, issue, long scoreboard",
                  *(r[k] for k in ("elapsed_ns","inst","registers","local_ld","dram_read",
                                     "l2_read","issue_pct","long_scoreboard_pct")))


if __name__=="__main__":
    args = sys.argv[1:]
    if not __debug__ or args not in ([],["isa"],["export"]):
        raise SystemExit("Run with assertions. isa and export require the original build.")
    if args:
        rows = list(code())
        schedule = list(placement(rows))
        save(VERSION,"instructions",rows)
        save(VERSION,"schedule",schedule)
        audit()
        if args==["isa"]:
            raise SystemExit
        assert "ERROR SUMMARY: 0 errors" in Path(f"results/v{VERSION}-memcheck.log").read_text()
        data = list(samples(SEEDS,VERSION,BINARY))
        save(VERSION,"mixer",data)
        save(VERSION,"summary",list(paired(data,SEEDS,WORDS)))
        save(VERSION,"compute",list(counters(VERSION,BINARY,launches)))
    check()
