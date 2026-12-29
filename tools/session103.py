"""Audit parallel prefill selection on the full frozen four-turn review."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

from isa103 import BINARY, NATIVE, save
from opening58 import B, digest, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import session85
import session89
import session99
from sweep76 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials89 import PAIRS

SOURCE = session99.SOURCE
BASE = Path("profiles/v103-session")
EXE = Path("build/v4-v103-session.exe")
VERSIONS = {89:session89.BASE,103:BASE}


def options():
    args = session99.options()[:-4]
    args[args.index("--quad-index")] = "--prefill-select"
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def export():
    log = audit_session(SOURCE,PAIRS,session89.BASE.with_suffix(".csv"),session89.BASE.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prefill_select","score_panel"))
    assert "anchor=unused " in log and "quad_index=1" not in log
    save("periods",list(shapes(BASE,session85.SHAPES)))
    save("products",list(products(BASE,103)))
    save("timeline",list(timeline71.compute(VERSIONS,session99.classify,by_grid=True)))


def check():
    check_trace(103,89,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True)
    timeline71.check(VERSIONS,103)
    data = read(B/"v103-timeline.csv")
    expected = read(B/"v89-sweeps.csv")
    for v in VERSIONS:
        totals = Counter()
        for span,prior in zip(read(B/f"v{v}-sweeps.csv"),expected,strict=True):
            assert all(span[k]==prior[k] for k in ("chunks","start_token","h2d_bytes","h2d_copies","d2d_bytes"))
            rows = {r["family"]:r for r in data if int(r["version"])==v and r["start_token"]==span["start_token"]}
            assert "index_2" in rows and "index_4" not in rows
            r = rows["select"]
            assert int(r["calls"])==int(rows["index_2"]["calls"])
            totals.update({k:int(r[k]) for k in timeline71.FIELDS})
        assert totals["calls"]==7510
        print(v,"selection seconds", {k:round(totals[k]/1e9,6) for k in timeline71.FIELDS[1:]})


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
