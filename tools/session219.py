"""Qualify the combined graph by accounting for the changes from each independent profile."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

from isa218 import NATIVE, BINARY, check as check_isa
from opening58 import B, digest, process, read
from route_cost import capture
from session59 import idle, record
from session74 import audit_session
import session105
import session147
import session148
import session192
import session218
from sweep147 import plan
from thermal69 import products, shapes, check_products
from tiles94 import save as write
import timeline71
from trials62 import validate
from trials147 import PAIRS

SOURCE = session192.SOURCE
BASE = Path("profiles/v219-session")
EXE = Path("build/v4-v219-session.exe")
FLAGS = ("--lane-delta","--lane-delta-64","--stream-narrow","--reuse-prefill","--bounded-values","--prompt-filter")
GRIDS = {"deltaGroup":("reader",512,1,1),"pairedValues":("boundedValues",9,4,256)}
SHAPES = tuple(GRIDS.get(s[0],s) for s in session192.SHAPES)


def save(name,rows):
    write(219,name,rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--eight-chunks")+1
    return [*args[:at],*FLAGS,*args[at:],"--audit-draws",str(BASE.with_suffix(".csv")),
            "--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if symbol.startswith("void lane_delta::"):
        return session218.classify(symbol,x,y,z)
    if "boundedValues(" in symbol or "short_list::" in symbol:
        return session148.classify(symbol,x,y,z)
    return session192.classify(symbol,x,y,z)


def export():
    prev = session147.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(k[2:].replace("-","_")+"=1" in log.splitlines() for k in FLAGS)
    assert "paired_experts=" not in log and "ten_chunks=1" not in log
    session147.save_turns(log,save)
    save("stages",list(capture(BASE,219,mixed=True)))
    save("timeline",list(timeline71.compute({219:BASE},classify,by_grid=True)))
    save("products",list(products(BASE,219)))
    save("periods",list(shapes(BASE,SHAPES)))
    check_products(219)
    save("joined",list(session105.joined({147:prev,219:BASE},classify)))


def grids(v):
    result = Counter()
    for r in read(B/f"v{v}-shapes.csv"):
        key = tuple(r[k] for k in ("start_token","kernel","grid_x","grid_y","grid_z","block_x"))
        result[key] += int(r["calls"])
    return result


def check():
    # Apply compact attention relative to ordinary v147. The reader difference
    # relative to v209 cancels the paired expert changes present in both traces.
    expected = grids(192)
    for new,base in ((148,147),(218,209)):
        expected.update(grids(new))
        expected.subtract(grids(base))
    assert min(expected.values())>=0
    actual = grids(219)
    assert actual==expected,(actual-expected,expected-actual)
    calls = Counter()
    for key,n in expected.items():
        calls[key[0]]+=n
    assert len(calls)==3 and sum(calls.values())==sum(int(r["calls"]) for r in read(B/"v219-sweeps.csv"))
    session218.check(219, verification=161, expected_calls=calls)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        idle()
        check_isa()
        validate(SOURCE,True,True,PAIRS)
        record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE,flush_ms=50)
    elif sys.argv[1:]==["export"]:
        export()
        check()
    else:
        assert len(sys.argv)==1
        check()
