"""Down-projection route addressing on complete eight-chunk routed strips."""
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

EXE = Path("build/address195/down_address.exe")
SHA = "b0b99c29beab4adfe03b4b85fd1c7bbe453e54c34e929e19a0486eaa57ebfaa8"
SEEDS = (195,196)


def samples():
    assert digest(EXE.read_bytes())==SHA
    route, = [r for r in read(B/"v147-checks.csv") if r["item"]=="routes"]
    assert digest(Path("results/v64-route.bin").read_bytes())==route["sha256"]
    for seed in SEEDS:
        base = Path(f"results/v195-strip-{seed}")
        identity(base,SHA)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def machine():
    prior = reference()
    names = [k for k in functions(EXE) if k in prior or "down_address" in k]
    for name,(n,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=n,sha256=sha)


def grid(bits):
    for arm in (0,1,2):
        for ref in launches(bits):
            if ref["arm"]!=8:
                continue
            row = dict(ref,arm=arm)
            if arm and row["index"]==9:
                kind = "unsigned int" if arm==1 else "int4"
                yield dict(row,kernel=f"void down_address::prepare<{kind}>",grid="(9, 1, 1)")
                row["kernel"] = f"void down_address::mainGrid<{bits+9}, {kind}>"
            if arm and row["index"]>=9:
                row["index"] += 1
            yield row


def counters():
    for bits,layer in ((4,2),(5,25)):
        mem = Path(f"results/v195-memcheck-{bits}")
        identity(mem,SHA)
        log = mem.with_suffix(".log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in range(3):
            assert f"195,{layer},{bits},{bits+1},130816,100663296,-1,{arm},{arm},0.000000" in log
        data = raw(EXE,SHA,Path(f"profiles/v195-strip-{bits}"),["195",str(bits)])
        for ref,r in zip(grid(bits),data,strict=True):
            assert all(ref[k]==r[k] for k in ("kernel","grid","block")),(ref,r)
            yield dict(**ref,**{k:r[k] for k in FIELDS})


def check():
    prior = reference()
    code = read(B/"v195-instructions.csv")
    assert len(code)==len({r["symbol"] for r in code})==len(prior)+6
    assert {r["symbol"]:r for r in code if r["symbol"] in prior}==prior
    stats = list(summary(read(B/"v195-strip.csv"),SEEDS))
    assert len(stats)==480
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v195-summary.csv")
    counters = iter(read(B/"v195-compute.csv"))
    for bits in (4,5):
        rows = []
        for ref in grid(bits):
            row = next(counters)
            assert all(str(v)==row[k] for k,v in ref.items())
            rows.append(row)
        for arm in (0,1,2):
            active = [r for r in rows if int(r["arm"])==arm and 9<=int(r["index"])<=9+bool(arm)]
            assert len(active)==(6 if arm else 3)
            print(bits+1,arm,"setup + main ns, instructions, global sectors, local ld/st",
                  *(sum(int(r[k]) for r in active) for k in ("elapsed_ns","inst","global_ld","local_ld","local_st")))
        for arm in (1,2):
            group = [r for r in stats if r["down"]==bits+1 and r["arm"]==arm]
            def values(order):
                return [r["change_pct"] for r in group if r["candidate_first"]==order]
            pooled = values(-1)
            wins = [{(r["layer"],r["start"]) for r in group if r["seed"]==s and
                     r["candidate_first"]==-1 and r["change_pct"]<0} for s in SEEDS]
            print(bits+1,arm,"wins on both seeds",len(wins[0]&wins[1]))
            print(bits+1,arm,"wins",sum(x<0 for x in pooled),len(pooled),"range",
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
        save(195,"instructions",list(machine()))
        save(195,"compute",metrics)
        save(195,"strip",rows)
        save(195,"summary",stats)
    check()
