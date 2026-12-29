"""Balance complete recurrent steps, including histories and the gate."""
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
import issue90
from opening58 import B, read, digest
from order92 import FIELDS, SQUARE
from reuse97 import raw
from strip73 import identity
from tiles94 import save

EXE = Path("build/taps104/recurrent_step.exe")
BINARY = "1e55e2ac729b44a331a8c61579d546b46c2eaf07ec0041751545980bd66fbc4f"
CASES = [(38400,2),(116736,6),(181248,14)]
SYMBOLS = ("convolutionILi1E","prepareJournal","gatedILb0E","_Z7preparePf","deltaGroupILi16ELi2ELi4E")
WORDS = 256*(12288+64+4096)+3*8192+4096*128


def samples(version=104,exe=EXE,binary=BINARY):
    assert digest(exe.read_bytes())==binary
    log = Path(f"results/v{version}-memcheck.log").read_text()
    assert "ERROR SUMMARY: 0 errors" in log
    for t,l in CASES:
        ref, = [r for r in read(B/"v90-compute.csv") if (int(r["token"]),int(r["layer"]),int(r["outputs"]))==(t,l,12288)]
        assert digest((issue90.SAMPLES/f"{t}-{l}-2048-12288.bin").read_bytes())==ref["sample_sha256"]
        assert f"{t},{l},{WORDS}" in log
    for seed in (version,version+1):
        base = Path(f"results/v{version}-step-{seed}")
        identity(base,binary)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summary(rows,version=104):
    data = iter(rows)
    for seed in (version,version+1):
        groups = {(t,l,g):[] for t,l in CASES for g in (0,1)}
        for p in range(24):
            k = (seed+p)%4
            order = SQUARE[3-k if seed%2 else k]
            for t,l in CASES[::-1] if seed%2 else CASES:
                for j in (0,1):
                    g = (j+seed+p)%2
                    times = {}
                    for slot,a in enumerate(order):
                        r = next(data)
                        fields = "seed token layer pass group slot arm".split()
                        assert tuple(int(r[f]) for f in fields)==(seed,t,l,p,g,slot,a+4*g)
                        assert min(int(r[f]) for f in ("before_mhz","after_mhz"))>0
                        times[a] = float(r["us"])
                        assert 0<times[a]<1e5
                    groups[t,l,g].append((order,times))
        for (t,l,g),times in groups.items():
            for a in (1,2,3):
                def compare(reverse):
                    sample = [x for o,x in times if reverse is None or (o.index(0)>o.index(a))==reverse]
                    assert len(sample)==(12 if reverse is not None else 24)
                    c,y = (median(r[k] for r in sample) for k in (0,a))
                    return c,y,round((y/c-1)*100,6)
                c,y,change = compare(None)
                yield dict(seed=seed,token=t,layer=l,control=g*4,arm=g*4+a,control_us=c,candidate_us=y,
                           change_pct=change,first_control_pct=compare(False)[2],first_test_pct=compare(True)[2])
    assert next(data,None) is None


def fingerprints():
    names = [name for name in functions(EXE) if any(k in name for k in SYMBOLS) or name.startswith("_ZN4taps")]
    for key,(n,sha) in sorted(instructions(EXE,sorted(names)).items()):
        yield dict(symbol=key,count=n,sha256=sha)


def kernels():
    for t,l in CASES:
        for arm in range(8):
            if arm<5:
                n = 256>>(arm%4)
                seq = [("convolution" if arm in (0,4) else "channels",(8192//n,1,1),n),
                       ("prepare",(32,256,1),128)]
            else:
                seq = [("prepareJournal" if arm==5 else "strip",(64,64 if arm==7 else 256,1),128)]
            for name,grid,n in seq+[("deltaGroup",(256,1,1),128),("gated",(8192,1,1),128)]:
                yield t,l,arm,name,grid,n


def counters():
    rows = raw(EXE,BINARY,Path("profiles/v104-step"),"profile")
    for (t,l,arm,name,grid,n),r in zip(kernels(),rows,strict=True):
        assert name in r["kernel"]
        yield dict(token=t,layer=l,arm=arm,**r)


def check():
    rows = list(summary(read(B/"v104-step.csv")))
    assert [{k:str(x) for k,x in r.items()} for r in rows]==read(B/"v104-summary.csv")
    prior = {r["symbol"]:r for r in read(B/"v103-instructions.csv") if any(k in r["symbol"] for k in SYMBOLS)}
    assert len(prior)==5
    new = set()
    for r in read(B/"v104-instructions.csv"):
        name = r["symbol"]
        if name in prior:
            assert prior.pop(name)==r
        else:
            assert name.startswith("_ZN4taps") and int(r["count"])>0 and len(r["sha256"])==64
            new.add(name)
    assert not prior and len(new)==5
    for (t,l,arm,name,grid,n),r in zip(kernels(),read(B/"v104-compute.csv"),strict=True):
        assert (t,l,arm)==tuple(int(r[k]) for k in ("token","layer","arm"))
        assert name in r["kernel"] and r["grid"]==str(grid) and r["block"]==str((n,1,1))
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
    for arm in (1,2,3,5,6,7):
        group = [r for r in rows if r["arm"]==arm]
        change = [r["change_pct"] for r in group]
        assert len(change)==6
        print(arm,"wins",sum(x<0 for x in change),"min median max",
              *(round(f(change),3) for f in (min,median,max)),"order",
              *(round(median(r[f] for r in group),3) for f in ("first_control_pct","first_test_pct")),
              "median saved us",round(median(r["control_us"]-r["candidate_us"] for r in group),3))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(samples())
        stats = list(summary(data))
        save(104,"step",data)
        save(104,"summary",stats)
        save(104,"compute",list(counters()))
        save(104,"instructions",list(fingerprints()))
    else:
        assert len(sys.argv)==1
    check()
