"""Check linked expert panels against full eight-chunk strips and native CUDA code."""
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from order92 import FIELDS
from strip146 import LAYERS, STARTS, launches, raw
from strip73 import identity
from tiles94 import save

BUILDS = {
    184: ("linked_gate","d89a4ca9422845fd82c506dcf90d38ee8b18c90f5cc5f775728a056ba7a28017"),
    185: ("pipe_gate","34fb3c9c5f9b67674378da79d713a66cb0e1bfb17e5e2676b78c8a90aeb2435a"),
    186: ("expanded_gate","7b5bb1fe5f39ddfa4dbc26f9d9cd86ef383d57a0f3784053d026c16c9d5c9d9d"),
}
SEEDS = (184,185)


def samples(v):
    name,sha = BUILDS[v]
    exe = Path(f"build/parity179/{name}.exe")
    assert digest(exe.read_bytes())==sha
    fingerprint, = [r for r in read(B/"v147-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==fingerprint["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v{v}-strip-{seed}")
        identity(base,sha)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summary(rows,seeds=SEEDS,layers=LAYERS):
    stream = iter(rows)
    for seed in seeds:
        for layer in layers:
            gate,down = (4 if layer<24 else 5),(5 if layer<16 else 6)
            for start in STARTS:
                times = defaultdict(list)
                for p in range(12) if start>=0 else [-1]:
                    cycle = (p+seed)%6
                    for j in range(3):
                        arm = (cycle//2+(2-j if cycle%2 else j))%3 if p>=0 else j
                        r = next(stream)
                        assert [int(r[k]) for k in ("seed","layer","gate","down","start","exact",
                                                    "pass","arm","order")]==[
                            seed,layer,gate,down,start,6144*8*2048,p,arm,j]
                        t = float(r["strip_ms"])
                        assert isfinite(t) and (t>0 if p>=0 else t==0)
                        times[arm].append((t,j))
                if start<0:
                    continue
                for arm in (1,2):
                    for order in (-1,0,1):
                        keep = [i for i,(_,j) in enumerate(times[0])
                                if order<0 or int(times[arm][i][1]<j)==order]
                        assert len(keep)==(12 if order<0 else 6)
                        base,test = (median(times[k][i][0] for i in keep) for k in (0,arm))
                        yield dict(seed=seed,layer=layer,gate=gate,down=down,start=start,
                                   arm=arm,candidate_first=order,control_ms=base,test_ms=test,
                                   change_pct=100*(test/base-1))
    assert next(stream,None) is None


def reference():
    def used(s):
        return s.startswith("_ZN12eight_window") or ("11RouteGroupsILi2048EE" in s and
                any(name in s for name in ("distribute","scheduleTails","stageGate","panelProjection","matrixExpert")))
    return {r["symbol"]:r for r in read(B/"v147-instructions.csv") if used(r["symbol"])}


def code(v):
    name,sha = BUILDS[v]
    exe = Path(f"build/parity179/{name}.exe")
    family = "expanded_gate" if v==186 else "linked_gate"
    control = reference()
    names = [n for n in functions(exe) if family in n or n in control]
    assert digest(exe.read_bytes())==sha
    for k,(count,fingerprint) in sorted(instructions(exe,names).items()):
        yield dict(symbol=k,count=count,sha256=fingerprint)


def check_code(v):
    machine = read(B/f"v{v}-instructions.csv")
    prior = reference()
    assert len(prior)==19
    assert len({r["symbol"] for r in machine})==len(machine)
    assert {r["symbol"]:r for r in machine if r["symbol"] in prior}==prior
    assert len(machine)==len(prior)+(6 if v==186 else 7)


def report(v):
    check_code(v)
    stats = list(summary(read(B/f"v{v}-strip.csv")))
    assert len(stats)==480 and [{k:str(x) for k,x in row.items()} for row in stats]==read(B/f"v{v}-summary.csv")
    for arm in (1,2):
        for bits in (4,5):
            subset = [r for r in stats if r["arm"]==arm and r["gate"]==bits]
            def changes(order):
                return [r["change_pct"] for r in subset if r["candidate_first"]==order]
            diffs = changes(-1)
            wins = {seed:{(r["layer"],r["start"]) for r in subset
                          if r["seed"]==seed and r["candidate_first"]==-1 and r["change_pct"]<0}
                    for seed in SEEDS}
            print("wins on both seeds",sorted(wins[SEEDS[0]] & wins[SEEDS[1]]))
            print(arm,bits,"wins",sum(v<0 for v in diffs),len(diffs),"min median max / control first / candidate first %",
                  *(round(v,3) for v in (min(diffs),median(diffs),max(diffs),median(changes(0)),median(changes(1)))))


def grid(v,bits):
    kernel = "linked" if v==184 else "pipelined"
    for arm in (0,1,2):
        for ref in launches(bits):
            if ref["arm"]!=8:
                continue
            row = dict(ref,arm=arm)
            i = row["index"]
            if v==186 and arm:
                if i==4:
                    x = 64 if arm==1 else 4
                    yield dict(row,kernel="expanded_gate::select",grid="(1, 1, 1)",block="(256, 1, 1)")
                    yield dict(row,index=5,kernel=f"void expanded_gate::expand<{bits+8}>",grid="(512, 3, 1)")
                    yield dict(row,index=6,kernel="expanded_gate::hotGrid",grid=str((x,192,64//x)))
                    row["kernel"] = f"void expanded_gate::missGrid<{bits+8}>"
                if i>=4:
                    row["index"]+=3
                yield row
                continue
            if arm and i==2:
                row["kernel"] = "linked_gate::schedule"
            if arm and i==4:
                row["kernel"] = f"void linked_gate::{kernel}<{bits+8}, {arm-1}>"
                row["grid"] = "(128, 268, 1)"
                yield row
                row = dict(row,kernel=f"void linked_gate::residual<{bits+8}>",grid="(64, 256, 1)")
            if arm and i>=4:
                row["index"]+=1
            yield row


def counters(v):
    name,sha = BUILDS[v]
    exe = Path(f"build/parity179/{name}.exe")
    for bits,layer in ((4,2),(5,25)):
        mem = Path(f"results/v{v}-memcheck-{bits}")
        identity(mem,sha)
        log = mem.with_suffix(".log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in range(3):
            assert f"184,{layer},{bits},{bits+1},130816,100663296,-1,{arm},{arm},0.000000" in log
        data = raw(exe,sha,Path(f"profiles/v{v}-strip-{bits}"),["184",str(bits)])
        for ref,r in zip(grid(v,bits),data,strict=True):
            assert all(ref[k]==r[k] for k in ("kernel","grid","block")),(ref,r)
            yield dict(**ref,**{k:r[k] for k in FIELDS})


def profile(v):
    rows = read(B/f"v{v}-compute.csv")
    assert len(rows)==(252 if v==186 else 228)
    for bits in (4,5):
        group = [r for r in rows if int(r["gate"])==bits]
        for row,ref in zip(group,grid(v,bits),strict=True):
            assert all(str(v)==row[k] for k,v in ref.items())
        for arm in (0,1,2):
            indices = (4,5,6,7) if v==186 else (4,5)
            subset = [r for r in group if int(r["arm"])==arm and int(r["index"]) in (indices if arm else (4,))]
            print(bits,arm,"ns, instructions, load sectors, local ld/st, DRAM read, shared loads",
                  *(sum(int(r[k]) for r in subset) for k in
                    ("elapsed_ns","inst","global_ld","local_ld","local_st","dram_read","shared_loads")))


if __name__=="__main__":
    options = [[str(v),*arg] for v in BUILDS for arg in ([],["export"])]
    if not __debug__ or (sys.argv[1:] and sys.argv[1:] not in options):
        raise SystemExit("Use linked184.py [184|185|186 [export]] with assertions enabled.")
    for v in ([int(sys.argv[1])] if sys.argv[1:] else BUILDS):
        print("version",v)
        if len(sys.argv)==3:
            save(v,"instructions",list(code(v)))
            save(v,"compute",list(counters(v)))
            rows = list(samples(v))
            save(v,"strip",rows)
            save(v,"summary",list(summary(rows)))
        report(v)
        profile(v)
