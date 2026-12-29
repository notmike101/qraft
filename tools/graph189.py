"""Compare exact folded mixer replay with both residual entry paths."""
from collections import defaultdict
from contextlib import closing
from math import isfinite
from pathlib import Path
import sqlite3
from statistics import median
import sys

from basalt70 import instructions
from opening58 import B, digest, read
from strip73 import identity
from tiles94 import save

EXE = Path("build/mixer189/graph_mixer.exe")
BINARY = "0961a92022d6a773b87a447523a20597a5e74d8263caf55ab8d1fbb060a16d1e"
SEEDS = range(189,193)
ORDER = ((0,1,2),(2,1,0),(1,2,0),(0,2,1),(2,0,1),(1,0,2))
SHAPES = ((256,0),(256,1),(240,0),(240,1))


def reference():
    old = [r for r in read(B/"v188-instructions.csv") if "parityUpILb1" not in r["symbol"]]
    old.extend(r for r in read(B/"v161-instructions.csv") if "injectPackedILi1" in r["symbol"])
    assert len(old)==8
    return {r["symbol"]:(int(r["count"]),r["sha256"]) for r in old}


def machine():
    assert digest(EXE.read_bytes())==BINARY
    for name,(count,sha) in sorted(instructions(EXE,list(reference())).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def samples():
    for seed in SEEDS:
        path = Path(f"results/v189-mixer-{seed}")
        identity(path,BINARY)
        assert not path.with_suffix(".err").read_bytes().strip()
        yield from read(path.with_suffix(".csv"))


def pairs(rows):
    it = iter(rows)
    for seed in SEEDS:
        for batch,inject in SHAPES[::1 if seed%2 else -1]:
            times = defaultdict(list)
            setup = {}
            for p in range(30):
                order = ORDER[(seed+p)%6]
                run = {}
                for pos,arm in enumerate(order):
                    r = next(it)
                    assert [int(r[k]) for k in ("seed","batch","inject","pass","position","arm","exact")]==[
                        seed,batch,inject,p,pos,arm,2*4*batch*(2*8192+2*2048+260+256)]
                    assert int(r["free_bytes"])>=640*1024**2
                    assert all(isfinite(float(r[k])) and float(r[k])>0 for k in ("mixer_us","setup_us","restore_us"))
                    assert setup.setdefault(arm,r["setup_us"])==r["setup_us"]
                    run[arm] = float(r["mixer_us"])
                for a,b in ((0,1),(0,2),(1,2)):
                    first = int(order.index(b)<order.index(a))
                    for side in (-1,first):
                        times[a,b,side].append((run[a],run[b]))
            for (base,arm,first),values in sorted(times.items()):
                assert len(values)==(30 if first<0 else 15)
                c,t = (median(x) for x in zip(*values))
                yield dict(seed=seed,batch=batch,inject=inject,base=base,arm=arm,candidate_first=first,
                           base_us=c,test_us=t,delta_us=round(t-c,6),change_pct=round(100*(t/c-1),6))
    assert next(it,None) is None


def report(stats):
    for batch,inject in SHAPES:
        for a,b in ((0,1),(0,2),(1,2)):
            cell = [r for r in stats if (r["batch"],r["inject"],r["base"],r["arm"])==(batch,inject,a,b)]
            v = [r["change_pct"] for r in cell if r["candidate_first"]==-1]
            ordered = [[r["change_pct"] for r in cell if r["candidate_first"]==o] for o in (0,1)]
            print(batch,inject,a,b,"wins",sum(x<0 for x in v),"by order",sum(x<0 for g in ordered for x in g),
                  "range,median",*(round(f(v),4) for f in (min,max,median)),
                  "orders",*(round(median(g),4) for g in ordered))
    for version in (147,179):
        old = [r for r in read(B/"v187-review.csv") if int(r["version"])==version]
        calls = [sum(int(r["calls"]) for r in old if r["family"]==f) for f in ("normalize","injectPacked")]
        assert calls==[30040,30040]
        for arm in (1,2):
            # Preserve correlation by pairing the two entry paths within each process.
            savings = [-sum(calls[r["inject"]]*r["delta_us"] for r in stats if
                        (r["seed"],r["batch"],r["base"],r["arm"],r["candidate_first"])==(seed,256,0,arm,-1))/1e6
                       for seed in SEEDS]
            print(version,arm,"projected savings s",*[round(s,6) for s in savings],"median",round(median(savings),6))


def check():
    rows = read(B/"v189-instructions.csv")
    assert len(rows)==8 and {r["symbol"]:(int(r["count"]),r["sha256"]) for r in rows}==reference()
    data = read(B/"v189-mixer.csv")
    result = list(pairs(data))
    assert [{k:str(v) for k,v in r.items()} for r in result]==read(B/"v189-summary.csv")
    report(result)
    print("minimum free MiB",min(int(r["free_bytes"]) for r in data)/1024**2)
    for key in ("setup_us","restore_us"):
        for mode in ("0","1"):
            vals = [float(r[key]) for r in data if r["inject"]==mode]
            print(key,mode,min(vals),median(vals),max(vals))

def timeline():
    base = Path("profiles/v189-timeline")
    identity(base,BINARY)
    with closing(sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        it = db.execute("""SELECT k.graphId,k.graphNodeId,k.start,k.end,s.value,k.gridY,k.gridX
                         FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                         WHERE k.graphId IS NOT NULL ORDER BY k.start""")
        ids = {}
        for b,inject in SHAPES:
            for replay in range(3):
                for arm in range(3):
                    previous = None
                    for node in range(12):
                        graph,key,a,z,name,gy,gx = next(it)
                        assert ids.setdefault((b,inject,arm,node),(graph,key))==(graph,key)
                        assert (gx,gy)==((b,1),(1,b//8),(512,b//16))[node%3]
                        yield dict(batch=b,inject=inject,replay=replay,arm=arm,node=node,kernel=name,
                                   ns=z-a,gap_ns=0 if previous is None else a-previous)
                        previous=z
        assert next(it,None) is None and len(set(ids.values()))==144


def audit_timeline():
    it = iter(read(B/"v189-systems.csv"))
    for b,inject in SHAPES:
        for replay in range(3):
            for arm in range(3):
                names = ("injectPacked" if inject else "normalize",
                         ("downActivated","signedDown","parityDown")[arm],
                         ("upCombined","signedUp","parityUp")[arm])
                for node in range(12):
                    r = next(it)
                    assert [int(r[k]) for k in ("batch","inject","replay","arm","node")]==[b,inject,replay,arm,node]
                    assert r["kernel"]==names[node%3] and int(r["ns"])>0
                    # Systems reports small overlaps at graph node boundaries.
                    # Preserve signed gaps and verify both start and end order.
                    gap = int(r["gap_ns"])
                    if node:
                        assert gap > -min(last,int(r["ns"]))
                    else:
                        assert gap==0
                    last = int(r["ns"])
    assert next(it,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires the original binaries, process logs and Systems profile.")
    if sys.argv[1:]:
        assert "ERROR SUMMARY: 0 errors" in Path("results/v189-memcheck.log").read_text()
        save(189,"instructions",list(machine()))
        save(189,"systems",list(timeline()))
        rows = list(samples())
        save(189,"mixer",rows)
        save(189,"summary",list(pairs(rows)))
    audit_timeline()
    check()
