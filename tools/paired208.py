"""Three-way replay of the paired Q6_K projection and two-stage gate permutation."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from linked184 import reference, summary, LAYERS, STARTS
from opening58 import B, digest, read
from strip73 import identity
from tiles94 import save

EXE = Path("build/phase201/paired_stage.exe")
SEEDS = (210,211)


def expected():
    ref = reference()
    for v,pattern in ((197,"folded_gate"),(207,"six_pair")):
        for r in read(B/f"v{v}-instructions.csv"):
            if pattern in r["symbol"] and "Li2EEEv" in r["symbol"]:
                ref[r["symbol"]] = r
    assert len(ref)==25
    return ref


def machine():
    src = expected()
    names = set(functions(EXE))
    assert src.keys()<=names,src.keys()-names
    code = instructions(EXE,sorted(src))
    for n,(size,h) in sorted(code.items()):
        assert (str(size),h)==(src[n]["count"],src[n]["sha256"]),n
        yield dict(symbol=n,count=size,sha256=h)


def verify():
    route, = [r for r in read(B/"v147-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    print(len(list(machine())),"verified GPU kernels",digest(EXE.read_bytes()))


def samples():
    sha = digest(EXE.read_bytes())
    for bits,l in ((4,2),(5,25)):
        stem = Path(f"results/v208-memcheck-{bits}")
        identity(stem,sha)
        log = stem.with_suffix(".log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in range(3):
            assert f"210,{l},{bits},{bits+1},130816,100663296,-1,{arm},{arm},0.000000,0,0" in log
    for seed in SEEDS:
        stem = Path(f"results/v208-strip-{seed}")
        identity(stem,sha)
        assert not stem.with_suffix(".err").read_bytes().strip()
        yield from read(stem.with_suffix(".csv"))

def compare(rows):
    # Reuse the original strip checker for order, rank counts and event coverage.
    original = list(summary(rows,SEEDS,LAYERS))
    events = defaultdict(lambda:defaultdict(list))
    for r in rows:
        before,after = (int(r[k]) for k in ("before_mhz","after_mhz"))
        if int(r["pass"])<0:
            assert before==after==0
            continue
        assert min(before,after)>0
        case = tuple(int(r[k]) for k in ("seed","layer","gate","down","start"))
        events[case][int(r["arm"])].append((float(r["strip_ms"]),int(r["order"]),before,after))
    assert len(events)==80
    for (seed,l,g,d,s),obs in events.items():
        for base,arm in ((0,1),(0,2),(1,2)):
            for order in (-1,0,1):
                keep = [(a,b) for a,b in zip(obs[base],obs[arm],strict=True)
                        if order<0 or int(b[1]<a[1])==order]
                assert len(keep)==(12 if order<0 else 6)
                x,y = zip(*keep)
                a,b = (median(z[0] for z in group) for group in (x,y))
                pct = 100*(b/a-1)
                if not base:
                    old, = (r for r in original if r["seed"]==seed and r["layer"]==l and r["start"]==s
                            and r["arm"]==arm and r["candidate_first"]==order)
                    assert old["change_pct"]==pct
                cx,cy = (median(value for z in group for value in z[2:]) for group in (x,y))
                yield dict(seed=seed,layer=l,gate=g,down=d,start=s,base=base,arm=arm,candidate_first=order,
                           control_ms=a,test_ms=b,change_pct=round(pct,7),base_mhz=cx,test_mhz=cy,
                           same_mhz=sum(u[2]==u[3]==v[2]==v[3] for u,v in keep))


def weighted(stats):
    # Use corresponding whole routed intervals for each gate / down format.
    history = read(B/"v194-down.csv")
    for trace in (147,192):
        spans = {}
        for g,d,n in ((4,5,1302),(4,6,744),(5,6,1488)):
            windows = [r for r in history if int(r["version"])==trace and r["chunks"]=="8"
                       and (int(r["gate"]),int(r["down"]))==(g,d)]
            assert len(windows)==n
            spans[g,d] = sum(int(r["span_ns"]) for r in windows)/1e9
        for seed in SEEDS:
            for base,arm in ((0,1),(0,2),(1,2)):
                for order in (-1,0,1):
                    changes = {}
                    for g,d in spans:
                        group = [r["change_pct"] for r in stats if (r["seed"],r["gate"],r["down"],r["base"],
                                 r["arm"],r["candidate_first"])==(seed,g,d,base,arm,order)]
                        assert len(group)==(10 if g==4 else 20)
                        changes[g,d] = median(group)
                    # Base and paired-only are identical paths on Q5_K down.
                    # Report their observed difference, price it at zero.
                    delta = sum(spans[k]*changes[k]/100 for k in spans if arm!=1 or k[1]!=5)
                    yield dict(trace=trace,seed=seed,base=base,arm=arm,candidate_first=order,
                               q4q5_pct=changes[4,5],q4q6_pct=changes[4,6],q5q6_pct=changes[5,6],
                               interval_s=round(sum(spans.values()),9),estimated_delta_s=round(delta,6))

def clocks(rows):
    # Subset with the same clock at all four sampled endpoints. Transitions
    # between samples are still possible. Keep every event in the main test.
    pairs = defaultdict(dict)
    for r in rows:
        if int(r["pass"])>=0:
            key = tuple(int(r[k]) for k in ("seed","layer","gate","down","start","pass"))
            pairs[key][int(r["arm"])]=r
    assert len(pairs)==960
    for seed in SEEDS:
        for g,d in ((4,5),(4,6),(5,6)):
            for base,arm in ((0,1),(0,2),(1,2)):
                all_pct,same = [],[]
                for key,group in pairs.items():
                    if (key[0],key[2],key[3])!=(seed,g,d):
                        continue
                    a,b = group[base],group[arm]
                    change = 100*(float(b["strip_ms"])/float(a["strip_ms"])-1)
                    all_pct.append(change)
                    if a["before_mhz"]==a["after_mhz"]==b["before_mhz"]==b["after_mhz"]:
                        same.append(change)
                yield dict(seed=seed,gate=g,down=d,base=base,arm=arm,pairs=len(all_pct),
                           median_pct=round(median(all_pct),6),same_pairs=len(same),
                           same_pct=round(median(same),6) if same else "")


def report(export=False):
    if export:
        verify()
        save(208,"instructions",list(machine()))
    refs = expected()
    src = read(B/"v208-instructions.csv")
    assert len(src)==25 and {r["symbol"]:r for r in src}==refs
    data = list(samples()) if export else read(B/"v208-strip.csv")
    stats = list(compare(data))
    spans = list(weighted(stats))
    for name,items in (("strip",data),("summary",stats),("weighted",spans),("clocks",list(clocks(data)))):
        if export:
            save(208,name,items)
        assert read(B/f"v208-{name}.csv")==[{k:str(v) for k,v in r.items()} for r in items]
    for base,arm in ((0,1),(0,2),(1,2)):
        for order in (-1,0,1):
            def matches(r):
                return (r["base"],r["arm"],r["candidate_first"])==(base,arm,order)
            times = [r["change_pct"] for r in stats if matches(r)]
            estimates = [r["estimated_delta_s"] for r in spans if matches(r)]
            print(base,arm,order,"wins",sum(x<0 for x in times),"of",len(times),
                  "min median max %",*(round(x,4) for x in (min(times),median(times),max(times))),
                  "estimated s",min(estimates),max(estimates))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"],["verify"]):
        raise SystemExit("Enable assertions and use optional verify|export")
    if sys.argv[1:]==["verify"]:
        verify()
    else:
        report(bool(sys.argv[1:]))
