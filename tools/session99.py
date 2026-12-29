"""Audit the opt-in scorer on a real review and attribute its exposed time."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

import account74
from isa99 import BINARY, NATIVE, save
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import session85
import session89
from sweep76 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials89 import PAIRS

SOURCE = "agent89-cache-norm89"
BASE = Path("profiles/v99-session")
EXE = Path("build/v4-v99-session.exe")
VERSIONS = {89:session89.BASE,99:BASE}


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--pack-norm")+1,"--quad-index")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if symbol.startswith("void indexPanel<"):
        assert (x,y,z)==(16,128,1)
        for k in (2,4):
            if symbol.startswith(f"void indexPanel<(int)16, (int){k}, (int)2, (int)0, (int)1>("):
                return f"index_{k}"
        raise ValueError(symbol)
    if symbol.startswith("void parallelSelect<"):
        assert symbol.startswith("void parallelSelect<(int)512, BlockFilter>(")
        assert (x,y,z)==(256,1,1)
        return "select"
    return session85.classify(symbol)


def export():
    log = audit_session(SOURCE,PAIRS,session89.BASE.with_suffix(".csv"),session89.BASE.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","quad_index","score_panel"))
    assert "anchor=unused " in log
    save("periods",list(shapes(BASE,session85.SHAPES)))
    save("products",list(products(BASE,99)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))


def check():
    check_trace(99,89,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True)
    account74.check(VERSIONS,99,((89,6),(99,6)),compact_down=(89,99),quad_gate=(89,99))
    data = read(B/"v99-timeline.csv")
    expected = read(B/"v89-sweeps.csv")
    for v,keys in ((89,2),(99,4)):
        grids = read(B/f"v{v}-shapes.csv")
        totals = Counter()
        for span,prior in zip(read(B/f"v{v}-sweeps.csv"),expected,strict=True):
            assert all(span[k]==prior[k] for k in ("chunks","start_token","h2d_bytes","h2d_copies","d2d_bytes"))
            start = span["start_token"]
            rows = {r["family"]:r for r in data if int(r["version"])==v and r["start_token"]==start}
            assert {k for k in rows if k.startswith("index_")}=={f"index_{keys}"}
            for tag,kernel in ((f"index_{keys}","indexPanel"),("select","parallelSelect")):
                r = rows[tag]
                g, = [x for x in grids if x["start_token"]==start and x["kernel"]==kernel]
                assert int(r["calls"])==int(g["calls"])==10*int(span["chunks"])
                assert r["summed_ns"]==g["elapsed_ns"]
                if v==89:
                    ref, = [x for x in read(B/"v92-exposure.csv")
                            if x["start_token"]==start and x["family"]=="other/"+kernel]
                    assert all(r[k]==ref[k] for k in timeline71.FIELDS)
                totals.update({k:int(r[k]) for k in timeline71.FIELDS})
        assert totals["calls"]==15020
        print(v,"score plus selection, seconds", {k:round(totals[k]/1e9,6) for k in timeline71.FIELDS[1:]})


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        idle()
        validate(SOURCE,True,True,PAIRS)
        record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE,flush_ms=50)
    elif sys.argv[1:]==["export"]:
        export()
        check()
    else:
        assert len(sys.argv)==1
        check()