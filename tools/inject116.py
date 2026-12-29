"""Check the full post-attention residual and FFN mixer probe."""
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from counters78 import METRICS
from mixer113 import paired, counters, samples
from opening58 import B, digest, read
from tiles94 import save

EXE = Path("build/inject116/inject_mixer.exe")
BINARY = "9d28cdccd5e4c23bff186a1a8cea22130be6208193a7c7fae7cbca833f4338c3"
SEEDS = range(116,120)
WORDS = 2*8192+260+256+2048
PREFIX = ("_Z6injectP","_ZN11packed_norm9normalizeILb0","_ZN11packed_norm10upCombined",
          "_ZN11packed_norm13downActivated")


def compare():
    assert digest(EXE.read_bytes())==BINARY
    names = sorted(n for n in functions(EXE) if n.startswith(PREFIX) or "injectPacked" in n)
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def check_isa():
    prior = {r["symbol"]:r for r in read(B/"v114-instructions.csv") if r["symbol"].startswith(PREFIX)}
    assert len(prior)==4
    expected = {1,2,4}
    for r in read(B/"v116-instructions.csv"):
        name = r["symbol"]
        if name in prior:
            assert prior.pop(name)==r,name
        else:
            arm, = (n for n in expected if f"injectPackedILi{n}E" in name)
            expected.remove(arm)
            assert int(r["count"])>0 and len(r["sha256"])==64
    assert not prior and not expected
    print("All four control kernels matched v114")


def launches():
    for arm in range(4):
        names = ["injectPacked"] if arm else ["inject","normalize"]
        for i,name in enumerate(names+["downActivated","upCombined"]):
            yield arm,i,name


def check():
    check_isa()
    stats = list(paired(read(B/"v116-mixer.csv"),SEEDS,WORDS))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v116-summary.csv")
    for batch in (256,240):
        for arm in (1,2,3):
            rows = [r for r in stats if r["batch"]==batch and r["arm"]==arm]
            pct = [r["change_pct"] for r in rows]
            print(batch,arm,"wins",sum(p<0 for p in pct),"of",len(pct),"min/median/max",
                  *(round(f(pct),3) for f in (min,median,max)),"orders",
                  *(round(median(r["change_pct"] for r in rows if r["reverse"]==j),3) for j in (0,1)))
    data = read(B/"v116-compute.csv")
    for (arm,index,name),r in zip(launches(),data,strict=True):
        assert (arm,index,name)==(int(r["arm"]),int(r["index"]),r["kernel"])
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
        if name=="injectPacked":
            assert r["grid"]==f"({256>>(arm-1)}, 1, 1)"
    for arm in range(4):
        print("Compute arm",arm,"ns, warp instructions, read/write bytes, local loads",
              *(sum(int(r[k]) for r in data if int(r["arm"])==arm)
                for k in ("elapsed_ns","inst","dram_read","dram_write","local_ld")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["isa"],["export"]):
        raise SystemExit("Use isa or export with assertions enabled.")
    if sys.argv[1:]:
        save(116,"instructions",list(compare()))
        check_isa()
        if sys.argv[1]=="isa":
            raise SystemExit
        data = list(samples(SEEDS,116,BINARY))
        save(116,"mixer",data)
        save(116,"summary",list(paired(data,SEEDS,WORDS)))
        save(116,"compute",list(counters(116,BINARY,launches)))
    check()
