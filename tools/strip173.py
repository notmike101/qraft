"""Signed Q6_K products on v151 strips. v173 excludes setup, v174 includes selection and conversion."""
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from order92 import FIELDS
from quad83 import coverage
from reuse97 import raw
from strip73 import identity
from strip151 import ARMS, launches, summary
from tiles94 import save

V = 174 if __name__=="__main__" and sys.argv[1:2]==["174"] else 173
EXE = Path("build/six173/prepared_six.exe")
BINARY = "6ad6d1e1a03c25cb3689107f9b22439d7b3d84eebda5fba5667110242d761cab"
if V==174:
    EXE = Path("build/six173/hot_six.exe")
    BINARY = "3d924fa1d017924f82b7503dfa6ebb4ec7c20528e52dff72e5f2741c92c77b93"
SEEDS = (173,174)


def controls():
    tags = ("distribute","scheduleTails","stageGate","eight_window5group","eight_window8gateGrid",
            "panelProjection","eight_window7projectILi14E","matrixExpertILi14E")
    control = {r["symbol"]:r for r in read(B/"v147-instructions.csv")
               if "RouteGroupsILi2048E" in r["symbol"] and any(t in r["symbol"] for t in tags)}
    assert len(control)==16,list(control)
    return control


def code():
    assert digest(EXE.read_bytes())==BINARY
    names = controls().keys()
    selected = [s for s in functions(EXE) if s in names or "prepared_six" in s]
    return [dict(symbol=s,count=str(n),sha256=h) for s,(n,h) in sorted(instructions(EXE,selected).items())]


def verify(rows):
    expected = controls()
    assert len(rows)==len(expected)+3
    assert {r["symbol"]:r for r in rows if r["symbol"] in expected}==expected
    tags = ("7prepare","9project16ILb0E","9project16ILb1E") if V==173 else (
        "10selectRows","10expandRows","9project16ILb1E")
    for tag in tags:
        assert sum("prepared_six"+tag in r["symbol"] for r in rows)==1
    print(len(expected),"original eight-chunk kernels match v147")


def route():
    ref, = (r for r in read(B/"v147-checks.csv") if r["item"]=="routes")
    assert digest(Path("results/v64-route.bin").read_bytes())==ref["sha256"]


def events():
    route()
    for seed in SEEDS:
        base = Path(f"results/v{V}-strip-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes()
        yield from read(base.with_suffix(".csv"))


def expected_launches(bits):
    reference = [r for r in launches(bits) if r["arm"]==0]
    assert len(reference)==36
    for arm in ARMS:
        for r in reference:
            row = dict(r,arm=arm)
            if V==173 and arm and r["index"]==9:
                row["kernel"] = f"void prepared_six::project16<{int(arm==4)}>"
            if V==174 and arm and r["index"]>=9:
                if r["index"]==9:
                    limit = 4 if arm==2 else 15
                    yield dict(row,kernel="prepared_six::selectRows",grid="(1, 1, 1)",block="(256, 1, 1)")
                    yield dict(row,index=10,kernel="prepared_six::expandRows",
                               grid=str((512,limit,1)),block="(256, 1, 1)")
                    yield dict(row,index=11,kernel="void prepared_six::project16<1>",
                               grid=str((128,min(128*limit,1072),1)))
                row["index"] += 3
            yield row


def counters():
    for bits,layer in ((4,16),(5,25)):
        log = Path(f"results/v{V}-memcheck-{bits}.log").read_text()
        assert "ERROR SUMMARY: 0 errors" in log
        for arm in ARMS:
            assert f"173,{layer},{bits},6,130816,100663296,-1,{arm},{arm},0.000000" in log
        base = Path(f"profiles/v{V}-strip-{bits}")
        rows = raw(EXE,BINARY,base,["173",str(bits)])
        for ref,r in zip(expected_launches(bits),rows,strict=True):
            assert all(ref[k]==r[k] for k in ("kernel","grid","block")),(ref,r)
            yield dict(**ref,**{k:r[k] for k in FIELDS})


def check():
    coverage(2048)
    verify(read(B/f"v{V}-instructions.csv"))
    assert read(B/f"v{V}-replay.csv")==[dict(sha256=BINARY)]
    stats = list(summary(read(B/f"v{V}-strip.csv"),SEEDS))
    assert [{k:str(x) for k,x in r.items()} for r in stats]==read(B/f"v{V}-summary.csv")
    for arm in ARMS[1:]:
        for seed in (*SEEDS,None):
            group = [r for r in stats if r["rows"]==arm and (not seed or r["seed"]==seed)]
            def changes(first):
                return [r["change_pct"] for r in group if r["first"]==first]
            c = changes(-1)
            print(arm,seed,"faster/total",sum(x<0 for x in c),len(c),"range, median, control/test first",
                  *(round(x,4) for x in (min(c),max(c),median(c),median(changes(0)),median(changes(arm)))))
    data = iter(read(B/f"v{V}-compute.csv"))
    for bits in (4,5):
        for ref in expected_launches(bits):
            row = next(data)
            assert all(str(v)==row[k] for k,v in ref.items()) and all(float(row[k])>=0 for k in FIELDS)
    assert next(data,None) is None
    for arm in ARMS:
        all_rows = [r for r in read(B/f"v{V}-compute.csv") if r["arm"]==str(arm)]
        if V==174:
            print(arm,"total ns by down stage",[(r["kernel"],sum(int(x["elapsed_ns"]) for x in all_rows
                  if x["index"]==r["index"])) for r in all_rows[:15] if int(r["index"])>=9])
        rows = [r for r in all_rows if int(r["index"])==(11 if V==174 and arm else 9)]
        print(arm,"main grid totals across six windows, issue and registers are medians",
              *(sum(int(r[k]) for r in rows) for k in ("elapsed_ns","inst","global_ld","dram_read","local_ld","local_st")),
              *(median(float(r[k]) for r in rows) for k in ("issue_pct","registers")))


if __name__=="__main__":
    args = sys.argv[2:] if V==174 else sys.argv[1:]
    if not __debug__ or args not in ([],["verify"],["export"]):
        raise SystemExit("Enable assertions. Verification and export require the original build and trace.")
    if args==["verify"]:
        route()
        verify(code())
    else:
        if args:
            times = list(events())
            stats = list(summary(times,SEEDS))
            profile = list(counters())
            kernels = code()
            verify(kernels)
            save(V,"replay",[dict(sha256=BINARY)])
            save(V,"strip",times)
            save(V,"summary",stats)
            save(V,"compute",profile)
            save(V,"instructions",kernels)
        check()
