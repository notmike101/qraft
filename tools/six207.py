"""Pair both Q6_K half scales without changing signed quantization or rank outputs."""
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from linked184 import summary, reference
from opening58 import B, read, digest
from six206 import FIELDS, SYMBOL, COUNTERS
from strip73 import identity
from tiles94 import save

EXE = Path("build/phase201/six_pair.exe")
SHA = "669885e9ecfd8b4d577a69dffa0bb326d34a8ce3bc8c73b88c3e921f34159cf6"
SEEDS = (207,208)
LAYERS = (16,23,24,25,32,39)


def machine():
    assert digest(EXE.read_bytes())==SHA
    route, = [r for r in read(B/"v147-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    ref = reference()
    names = [n for n in functions(EXE) if n in ref or "six_pair" in n]
    for n,(count,h) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=n,count=count,sha256=h)


def routes():
    from collections import Counter
    from strip146 import STARTS
    data = Path("results/v64-route.bin").read_bytes()
    ref, = [r for r in read(B/"v147-checks.csv") if r["item"]=="routes"]
    assert digest(data)==ref["sha256"] and len(data)==40*192574*8
    for l in LAYERS:
        for start in STARTS:
            if start<0:
                continue
            for window in range(3):
                pos = start+window*2048
                i = (l*192574+pos)*8
                panel = data[i:i+2048*8]
                assert len(panel)==2048*8
                assert all(len(set(panel[j:j+8]))==8 for j in range(0,len(panel),8))
                counts = Counter(panel)
                pairs = sum((n+3)//16 for n in counts.values())
                used = sum(n if n%16>=13 else (n//16)*16 for n in counts.values())
                yield dict(layer=l,start=start,window=window,position=pos,active_experts=len(counts),
                           pairs=pairs,paired_routes=used,other_routes=len(panel)-used)


def check_routes():
    from strip146 import STARTS
    records = iter(read(B/"v207-routes.csv"))
    counters = read(B/"v206-compute.csv")
    for l in LAYERS:
        for start in STARTS:
            if start<0:
                continue
            for w in range(3):
                r = next(records)
                assert [int(r[k]) for k in ("layer","start","window","position")]==[l,start,w,start+2048*w]
                assert int(r["paired_routes"])+int(r["other_routes"])==2048*8
                assert 13*int(r["pairs"])<=int(r["paired_routes"])<=16*int(r["pairs"])
                if l==25 and start==130816:
                    assert 512*int(r["pairs"])==int(counters[w]["active_warps"])
    assert next(records,None) is None


def samples():
    for seed in SEEDS:
        log = Path(f"results/v207-strip-{seed}")
        identity(log,SHA)
        assert not log.with_suffix(".err").read_bytes().strip()
        yield from read(log.with_suffix(".csv"))


def compute():
    import ncu_report as nr
    for b,l in ((4,16),(5,25)):
        base = Path(f"results/v207-memcheck-{b}")
        identity(base,SHA)
        log = base.with_suffix(".log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for a in range(3):
            assert f"207,{l},{b},6,130816,100663296,-1,{a},{a},0.000000" in log
    ctx = nr.load_report("profiles/v207-six.ncu-rep")
    rg = ctx.range_by_idx(0)
    assert rg.num_actions()==18
    for i in range(9):
        arm,window = divmod(i,3)
        a = rg.action_by_idx(2*i)
        other = rg.action_by_idx(2*i+1)
        assert "projectILi14ELi4ELi8ELi4" in other.name(nr.IAction.NameBase_MANGLED)
        name = a.name(nr.IAction.NameBase_MANGLED)
        assert (name==SYMBOL["symbol"] if not arm else f"six_pair7productILi{arm}E" in name)
        def val(k):
            return a.metric_by_name(k).value()
        assert [val("launch__grid_dim_"+d) for d in "xyz"]==[128,1072,1]
        assert val("launch__block_size")==128 and val("inst_executed")==val(FIELDS["inst"])
        pc = "smsp__pcsamp_"
        prefix = pc+"warps_issue_stalled_"
        info = {k:int(val(pc+k)) for k in ("interval_cycles","dropped_bytes","buffer_overflow")}
        info["not_issued"] = sum(val(k) for k in a.metric_names()
                                 if k.startswith(prefix) and k.endswith("_not_issued"))
        yield dict(arm=arm,window=window,symbol=name,**info,
                   **{k:val(prefix+k+"_not_issued") for k in COUNTERS},
                   **{k:val(v) for k,v in FIELDS.items()})


def price(stats):
    # The measured denominator is the complete strip, including the gates.
    # Weight complete intervals once. Do not also add the down launch times.
    history = read(B/"v194-down.csv")
    for trace in (147,192):
        spans = {}
        for gate in (4,5):
            windows = [x for x in history if int(x["version"])==trace and x["chunks"]=="8"
                       and int(x["gate"])==gate and x["down"]=="6"]
            assert len(windows)==(744 if gate==4 else 1488)
            spans[gate] = sum(int(x["span_ns"]) for x in windows)/1e9
        for arm in (1,2):
            for seed in SEEDS:
                for order in (-1,0,1):
                    changes = {}
                    for gate in spans:
                        group = [r["change_pct"] for r in stats if r["seed"]==seed and r["arm"]==arm
                                 and r["gate"]==gate and r["candidate_first"]==order]
                        assert len(group)==(10 if gate==4 else 20)
                        changes[gate] = median(group)
                    yield dict(trace=trace,arm=arm,seed=seed,candidate_first=order,
                               gate4_pct=round(changes[4],6),gate5_pct=round(changes[5],6),
                               interval_s=round(sum(spans.values()),9),
                               estimated_delta_s=round(sum(spans[g]*changes[g]/100 for g in spans),6))

def check_machine():
    ref = reference()
    machine = read(B/"v207-instructions.csv")
    assert len(machine)==len(ref)+2==21
    assert {r["symbol"]:r for r in machine if r["symbol"] in ref}==ref
    counters = read(B/"v207-compute.csv")
    assert len(counters)==9
    for arm in range(3):
        rows = counters[3*arm:3*arm+3]
        for i,(r,b) in enumerate(zip(rows,read(B/"v206-compute.csv"),strict=True)):
            assert r["symbol"] in {s["symbol"] for s in machine}
            assert (r["symbol"]==SYMBOL["symbol"] if not arm else f"six_pair7productILi{arm}E" in r["symbol"])
            assert int(r["arm"])==arm and int(r["window"])==i and r["global_st"]==b["global_st"]
            assert int(r["interval_cycles"])==1024 and int(r["dropped_bytes"])==int(r["buffer_overflow"])==0
            assert float(r["local_ld"])==float(r["local_st"])==0
            # All three grids have the same active pair count as v206.
            assert float(b["inst"])-float(r["inst"])==(0,60,149)[arm]*int(b["active_warps"])
        print(arm,"profile sums",{k:sum(int(float(r[k])) for r in rows)
                                  for k in ("elapsed_ns","inst","global_ld","dram_read")})


def report(export):
    if export:
        save(207,"instructions",list(machine()))
        save(207,"compute",list(compute()))
        save(207,"routes",list(routes()))
    check_machine()
    check_routes()
    raw = list(samples()) if export else read(B/"v207-strip.csv")
    stats = list(summary(raw,SEEDS,LAYERS))
    priced = list(price(stats))
    for name,rows in (("strip",raw),("summary",stats),("weighted",priced)):
        if export:
            save(207,name,rows)
        assert read(B/f"v207-{name}.csv")==[{k:str(v) for k,v in r.items()} for r in rows]
    for arm in (1,2):
        wins = []
        for seed in SEEDS:
            keep = [r for r in stats if r["arm"]==arm and r["seed"]==seed and r["candidate_first"]==-1]
            wins.append({(r["layer"],r["start"]) for r in keep if r["change_pct"]<0})
            print("arm",arm,"seed",seed,"median",round(median(r["change_pct"] for r in keep),3),
                  "wins",len(wins[-1]),"of",len(keep))
        print("wins both seeds",len(wins[0]&wins[1]))
        for order in (-1,0,1):
            group = [r["change_pct"] for r in stats if r["arm"]==arm and r["candidate_first"]==order]
            values = [r["estimated_delta_s"] for r in priced if r["arm"]==arm and r["candidate_first"]==order]
            print("candidate first",order,"min median max",*(round(x,4) for x in (min(group),median(group),max(group))),
                  "estimated s",min(values),max(values))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions and use optional export")
    report(bool(sys.argv[1:]))
