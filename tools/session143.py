"""Profile signed Q8 with compact attention on a fresh four-turn review."""
from pathlib import Path
import subprocess
import sys

from isa142 import BINARY, NATIVE
from tiles94 import save as write
import session137
import session142
from opening58 import B, digest, process, read
from session59 import idle, record
from session74 import audit_session
import session131
from sweep76 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials131 import PAIRS

SOURCE = "agent131-cache-values131"
BASE = Path("profiles/v143-session")
EXE = Path("build/v4-v143-session.exe")
VERSIONS = {131:session131.BASE,143:BASE}
SHAPES = (*session142.SHAPES[:-2],("boundedValues",9,4,256),("combine",16,256,1))


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--pair-values")+1
    args[at:at] = ["--signed-prompt","--bounded-values","--prompt-filter"]
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if "byte_q8::product<" in symbol:
        return session142.classify(symbol,x,y,z)
    return session137.classify(symbol,x,y,z)


def save(name,rows):
    write(143,name,rows)


def export():
    prev = session131.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values","signed_prompt","bounded_values","prompt_filter"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    save("products",list(products(BASE,143)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("pairedValues",17,4,256),SHAPES[-1]))))


def check():
    session131.compare_profiles(131,143,BINARY,VERSIONS,("pairedValues",17),("boundedValues",9),filter_rows=True)
    session137.check_selection(143)
    session142.check_projections(143)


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
