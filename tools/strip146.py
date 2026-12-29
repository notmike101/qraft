"""Check equal-length six- and eight-chunk expert strips on SM 86."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

from isa103 import compare
from opening58 import B, digest, read
from order92 import FIELDS
from reuse97 import raw
from route109 import kernels
from strip73 import identity
from tiles94 import save

ROOT = Path("build/eight146")
EXE = ROOT/"eight_window.exe"
BINARY = "504b4dd68ec3b794207d4d605e8b1f089b3f955566b184921316d08801ae2e47"
ENGINE = "6b41861531a41d02b301e35e9e7a11fa9cfefcfa3de2c9ca9222c7192568c019"
LAYERS = (2,7,16,23,24,25,32,39)
SEEDS = (146,147)
STARTS = (0,67584,130816,172032,186368,-1,-2,-3,-4,-5,-6)


def samples():
    route, = (r for r in read(B/"v143-checks.csv") if r["item"]=="routes")
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v146-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes()
        yield from read(base.with_suffix(".csv"))


def summary(rows,*,seeds=SEEDS,starts=STARTS,arms=(6,8),positions=6144,fields=("six_ms","eight_ms")):
    data = iter(rows)
    old,new = arms
    for seed in seeds:
        for layer in LAYERS:
            gate,down = (4 if layer<24 else 5),(5 if layer<16 else 6)
            for start in starts:
                values = defaultdict(list)
                for p in range(10) if start>=0 else [-1]:
                    order = arms[::-1] if p>=0 and (p+seed)%2 else arms
                    for i,parts in enumerate(order):
                        r = next(data)
                        assert [int(r[k]) for k in ("seed","layer","gate","down","start","exact",
                                                    "pass","arm","order")]==[
                            seed,layer,gate,down,start,positions*8*2048,p,parts,i if p>=0 else parts]
                        t = float(r["strip_ms"])
                        assert (t>0 if p>=0 else t==0)
                        if p>=0:
                            values[parts,order[0]].append(t)
                if start<0:
                    continue
                for first in (*arms,0):
                    def times(arm):
                        return values[arm,first] if first else values[arm,old]+values[arm,new]
                    assert len(times(old))==len(times(new))==(5 if first else 10)
                    a,b = median(times(old)),median(times(new))
                    yield dict(seed=seed,layer=layer,gate=gate,down=down,start=start,first=first,
                               **{fields[0]:a,fields[1]:b},change_pct=100*(b/a-1))
    assert next(data,None) is None


def launches(bits):
    for arm in (6,8):
        for window in range(24//arm):
            for i,(name,x,y,threads) in enumerate(kernels(bits,0)):
                if arm==8:
                    name = name.replace("1536","2048").replace("quad_routes::","eight_window::")
                    name = name.replace("compact_down::","eight_window::")
                    if i in (4,5):
                        name = name.replace(", 4, ",", ",1)
                    if i==0:
                        x = 64
                    y = {3:4288,4:536,9:1072}.get(i,y)
                yield dict(gate=bits,arm=arm,window=window,index=i,kernel=name,
                           grid=str((x,y,1)),block=str((threads,1,1)))


def counters():
    for bits,layer in ((4,2),(5,25)):
        log = Path(f"results/v146-memcheck-{bits}.log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in (6,8):
            assert f"146,{layer},{bits},{bits+1},130816,100663296,-1,{arm},{arm},0.000000" in log
        base = Path(f"profiles/v146-strip-{bits}")
        data = raw(EXE,BINARY,base,["146",str(bits)])
        for ref,r in zip(launches(bits),data,strict=True):
            assert all(ref[k]==r[k] for k in ("kernel","grid","block")),(ref,r)
            yield dict(**ref,**{k:r[k] for k in FIELDS})


def check():
    ref = read(B/"v142-instructions.csv")
    assert len(ref)==524 and ref==read(B/"v146-engine.csv")
    code = read(B/"v146-strip-isa.csv")
    prior = {r["symbol"]:r for r in ref}
    assert len({r["symbol"] for r in code})==len(code)==517
    shared = [r for r in code if r["symbol"] in prior]
    assert len(shared)==498 and all(r==prior[r["symbol"]] for r in shared)
    control = [r for r in shared if "RouteGroupsILi1536E" in r["symbol"]]
    assert len(control)==37
    print("Unchanged engine kernels",len(ref),"common kernels",len(shared),"control fingerprints",len(control))
    stats = list(summary(read(B/"v146-strip.csv")))
    assert len(stats)==240
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v146-summary.csv")
    for name in ("all",146,147,(4,5),(4,6),(5,6)):
        rows = [r for r in stats if name in ("all",r["seed"],(r["gate"],r["down"]))]
        def changes(first):
            return [r["change_pct"] for r in rows if r["first"]==first]
        c = changes(0)
        print(name,"faster/total",sum(x<0 for x in c),len(c),"min/median/max % and 6/8 first",
              *(round(x,4) for x in (min(c),median(c),max(c),median(changes(6)),median(changes(8)))))
    counts = read(B/"v146-compute.csv")
    assert len(counts)==168
    for bits in (4,5):
        rows = [r for r in counts if int(r["gate"])==bits]
        for ref,row in zip(launches(bits),rows,strict=True):
            assert all(str(v)==row[k] for k,v in ref.items())
        for arm in (6,8):
            group = [r for r in rows if int(r["arm"])==arm]
            print(bits,arm,"counters: ns, instructions, global load, local ld/st, DRAM read",
                  *(sum(int(r[k]) for r in group) for k in
                    ("elapsed_ns","inst","global_ld","local_ld","local_st","dram_read")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires both binaries and local records.")
    if sys.argv[1:]:
        rows = list(samples())
        save(146,"strip",rows)
        save(146,"summary",list(summary(rows)))
        save(146,"compute",list(counters()))
        save(146,"engine",list(compare(ROOT/"spec150.exe",ENGINE)))
        save(146,"strip-isa",list(compare(EXE,BINARY)))
    check()
