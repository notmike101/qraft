"""Complete residual mixer with folded activation and optional producer/consumer fusion."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from counters78 import METRICS
from opening58 import B, digest, read
from strip73 import identity
from tiles94 import save

EXE = Path("build/mixer113/fold_mixer.exe")
BINARY = "850a6ec6af9f0bcd5ceb78848647ba2974af2f0e2256ac2be945ade7a7698fb7"
SEEDS = range(113,117)
COMMON = ("_Z12zippedPromptILi8192E","_Z12zippedPromptILi256E","_ZN11packed_norm9normalizeILb0",
          "_ZN11packed_norm17activatePositions","_ZN11packed_norm7combine","_ZN11prompt_fold10projectionILi256E")
NEW = ("activateFolded","downActivated","upCombined")


def compare():
    assert digest(EXE.read_bytes())==BINARY
    names = sorted(n for n in functions(EXE) if n.startswith(COMMON) or any(t in n for t in NEW))
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def check_isa(rows):
    prior = {r["symbol"]:r for r in read(B/"v112-instructions.csv") if r["symbol"].startswith(COMMON)}
    assert len(prior)==6 and len(rows)==9
    pending = set(NEW)
    for r in rows:
        name = r["symbol"]
        if name in prior:
            assert r==prior.pop(name),name
        else:
            pending.remove(next(n for n in NEW if n in name))
            assert int(r["count"])>0 and len(r["sha256"])==64
    assert not prior and not pending


def samples(seeds=SEEDS,version=113,binary=BINARY):
    for seed in seeds:
        path = Path(f"results/v{version}-mixer-{seed}")
        identity(path,binary)
        assert not path.with_suffix(".err").read_bytes().strip()
        yield from read(path.with_suffix(".csv"))


def paired(rows,seeds=SEEDS,words_per_position=None):
    it = iter(rows)
    for seed in seeds:
        for batch in (256,240):
            times = defaultdict(list)
            for p in range(20):
                reverse = (seed+p)%2
                for j in range(4):
                    arm = 3-j if reverse else j
                    r = next(it)
                    words = batch*(words_per_position or (8192*(1+(arm!=3))+260+2048))
                    assert [int(r[k]) for k in ("seed","batch","pass","arm","order","exact")]==[
                        seed,batch,p,arm,j,words]
                    assert 0<float(r["ms"])<100
                    times[reverse,arm].append(float(r["ms"]))
            for order in (0,1):
                assert all(len(times[order,k])==10 for k in range(4))
                control = median(times[order,0])
                for arm in (1,2,3):
                    test = median(times[order,arm])
                    previous = median(times[order,arm-1])
                    yield dict(seed=seed,batch=batch,reverse=order,arm=arm,control_ms=control,test_ms=test,
                               change_pct=round(100*(test/control-1),6),increment_pct=round(100*(test/previous-1),6))
    assert next(it,None) is None


def launches():
    for arm in range(4):
        names = ["normalize"]
        names += (["zippedPrompt","activateFolded" if arm else "activatePositions"]
                  if arm<=1 else ["downActivated"])
        names += (["upCombined"] if arm==3 else ["projection" if arm else "zippedPrompt","combine"])
        for index,name in enumerate(names):
            yield arm,index,name


def counters(version=113,binary=BINARY,sequence=launches):
    base = Path(f"profiles/v{version}-mixer")
    identity(base,binary)
    assert json.loads(base.with_suffix(".args").read_bytes())==[str(version),"profile"]
    units,*data = read(Path(str(base)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in data})==1
    for (arm,index,name),r in zip(sequence(),data,strict=True):
        assert name in r["Kernel Name"] and r["CC"]=="8.6",r["Kernel Name"]
        yield dict(arm=arm,index=index,kernel=name,grid=r["Grid Size"],block=r["Block Size"],
                   **{k:r[v].replace(",","") for k,v in METRICS.items()})


def mixer_seconds():
    # The up and query products share a grid. Separate them by input width.
    shapes = read(B/"v112-shapes.csv")
    products = read(B/"v112-products.csv")
    groups = [[r for r in products if (int(r["inputs"]),int(r["outputs"]))==shape]
              for shape in ((8192,260),(256,8192))]
    groups += [[r for r in shapes if r["kernel"]==name and int(r["grid_x"])==gx]
               for name,gx in (("normalize",256),("activatePositions",64),("combine",8))]
    assert all(sum(int(r["calls"]) for r in group)==60080 for group in groups)
    return [sum(int(r["elapsed_ns"]) for r in group)/1e9 for group in groups]


def check():
    check_isa(read(B/"v113-instructions.csv"))
    stats = list(paired(read(B/"v113-mixer.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v113-summary.csv")
    parts = mixer_seconds()
    print("v112 summed seconds for down, up, norm, activation, combine and total:",*parts,sum(parts))
    for b in (256,240):
        for arm in (1,2,3):
            rows = [r for r in stats if r["batch"]==b and r["arm"]==arm]
            pct = [r["change_pct"] for r in rows]
            print(b,arm,"wins",sum(p<0 for p in pct),"of",len(pct),"min/median/max",
                  *(round(f(pct),3) for f in (min,median,max)),"orders",
                  *(round(median(r["change_pct"] for r in rows if r["reverse"]==j),3) for j in (0,1)),
                  "vs prior arm",round(median(r["increment_pct"] for r in rows),3))
    data = read(B/"v113-compute.csv")
    for (arm,index,name),r in zip(launches(),data,strict=True):
        assert (arm,index,name)==(int(r["arm"]),int(r["index"]),r["kernel"])
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
    for arm in range(4):
        print("Compute arm",arm,"ns, warp instructions, read/write bytes, local loads",
              *(sum(int(r[k]) for r in data if int(r["arm"])==arm)
                for k in ("elapsed_ns","inst","dram_read","dram_write","local_ld")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["isa"],["export"]):
        raise SystemExit("Run with assertions enabled. Optional argument isa or export.")
    if sys.argv[1:]:
        save(113,"instructions",list(compare()))
        check_isa(read(B/"v113-instructions.csv"))
        if sys.argv[1]=="isa":
            print("Matched five control kernels and the existing folded projection")
            raise SystemExit
        data = list(samples())
        save(113,"mixer",data)
        save(113,"summary",list(paired(data)))
        save(113,"compute",list(counters()))
    check()
