"""Gate input permutation on complete eight-chunk routed strips."""
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from linked184 import reference, summary
from opening58 import B, digest, read
from order92 import FIELDS
from strip73 import identity
from strip146 import launches, raw
from tiles94 import save

EXE = Path("build/gate197/folded_gate.exe")
SHA = "dfca57197c6c9095b7ad871b28365849f58bab4ac3fee124637c37434c436a16"
SEEDS = (197,198)


def samples():
    assert digest(EXE.read_bytes())==SHA
    route, = [r for r in read(B/"v147-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v197-strip-{seed}")
        identity(base,SHA)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def machine():
    prior = reference()
    names = [k for k in functions(EXE) if k in prior or "folded_gate" in k]
    for name,(n,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=n,sha256=sha)


def grid(bits):
    for arm in (0,1,2):
        for ref in launches(bits):
            if ref["arm"]!=8:
                continue
            row = dict(ref,arm=arm)
            if arm and row["index"]==3:
                row["kernel"] = f"void folded_gate::stage<{arm}>"
            if arm and row["index"] in (4,5):
                width = 32 if row["index"]==4 else 16
                row["kernel"] = f"void folded_gate::project<{bits+8}, {width}, {arm}>"
            yield row


def counters():
    for bits,layer in ((4,2),(5,25)):
        mem = Path(f"results/v197-memcheck-{bits}")
        identity(mem,SHA)
        log = mem.with_suffix(".log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in range(3):
            assert f"197,{layer},{bits},{bits+1},130816,100663296,-1,{arm},{arm},0.000000" in log
        data = raw(EXE,SHA,Path(f"profiles/v197-strip-{bits}"),["197",str(bits)])
        for ref,r in zip(grid(bits),data,strict=True):
            assert all(ref[k]==r[k] for k in ("kernel","grid","block")),(ref,r)
            yield dict(**ref,**{k:r[k] for k in FIELDS})


def price(stats):
    # Estimate only the grouped eight-chunk region. Each sampled strip includes
    # all route preparation, gate/down grids and scatter. No price for singles.
    spans = [r for r in read(B/"v194-down.csv") if r["version"]=="147" and r["chunks"]=="8"]
    assert len(spans)==3534
    for arm in (1,2):
        for seed in SEEDS:
            for order in (-1,0,1):
                for gate,down,layers,samples in ((4,5,14,10),(4,6,8,10),(5,6,16,20)):
                    windows = [r for r in spans if (int(r["gate"]),int(r["down"]))==(gate,down)]
                    assert len(windows)==93*layers
                    cells = [r for r in stats if (r["arm"],r["seed"],r["candidate_first"],r["gate"],r["down"])
                             ==(arm,seed,order,gate,down)]
                    assert len(cells)==samples
                    elapsed = sum(int(r["span_ns"]) for r in windows)
                    change = median(r["change_pct"] for r in cells)
                    yield dict(arm=arm,seed=seed,candidate_first=order,gate=gate,down=down,
                               cells=samples,wins=sum(r["change_pct"]<0 for r in cells),
                               change_pct=change,reference_ns=elapsed,estimated_saved_ms=-elapsed*change/1e8)


def check():
    prior = reference()
    code = read(B/"v197-instructions.csv")
    assert len(code)==len({r["symbol"] for r in code})==len(prior)+10
    assert {r["symbol"]:r for r in code if r["symbol"] in prior}==prior
    stats = list(summary(read(B/"v197-strip.csv"),SEEDS))
    assert len(stats)==480
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v197-summary.csv")
    estimates = list(price(stats))
    assert [{k:str(v) for k,v in r.items()} for r in estimates]==read(B/"v197-price.csv")
    for arm in (1,2):
        for seed in SEEDS:
            print("estimated ms saved, all / control first / candidate first",arm,seed,
                  *(round(sum(r["estimated_saved_ms"] for r in estimates if r["arm"]==arm
                              and r["seed"]==seed and r["candidate_first"]==i),3) for i in (-1,0,1)))
    counters = iter(read(B/"v197-compute.csv"))
    for bits in (4,5):
        rows = []
        for ref in grid(bits):
            row = next(counters)
            assert all(str(v)==row[k] for k,v in ref.items())
            rows.append(row)
        for arm in (0,1,2):
            for stage in (3,4,5):
                active = [r for r in rows if int(r["arm"])==arm and int(r["index"])==stage]
                assert len(active)==3
                print(bits,arm,stage,"ns, instructions, global sectors read/write, local ld/st",
                      *(sum(int(r[k]) for r in active) for k in
                        ("elapsed_ns","inst","global_ld","global_st","local_ld","local_st")))
        for arm in (1,2):
            group = [r for r in stats if r["gate"]==bits and r["arm"]==arm]
            def values(order):
                return [r["change_pct"] for r in group if r["candidate_first"]==order]
            pooled = values(-1)
            wins = [{(r["layer"],r["start"]) for r in group if r["seed"]==s and
                     r["candidate_first"]==-1 and r["change_pct"]<0} for s in SEEDS]
            print(bits,arm,"wins on both seeds",len(wins[0]&wins[1]))
            print(bits,arm,"wins",sum(x<0 for x in pooled),len(pooled),"range",
                  round(min(pooled),3),round(max(pooled),3),"median, control first, candidate first",
                  *(round(median(values(i)),3) for i in (-1,0,1)))
    assert next(counters,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the private executable, logs and Compute reports.")
    if sys.argv[1:]:
        rows = list(samples())
        stats = list(summary(rows,SEEDS))
        metrics = list(counters())
        save(197,"instructions",list(machine()))
        save(197,"compute",metrics)
        save(197,"strip",rows)
        save(197,"summary",stats)
        save(197,"price",list(price(stats)))
    check()
