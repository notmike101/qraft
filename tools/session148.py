"""Profile compact attention with eight-chunk windows on a fresh four-turn review."""
from pathlib import Path
import subprocess
import sys

from isa147 import BINARY, NATIVE
from tiles94 import save as write
import session137
import session147
from opening58 import B, digest, process, read
from session59 import idle, record
from session74 import audit_session
import session131
from sweep147 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials147 import PAIRS

SOURCE = "agent147-cache-eight147"
BASE = Path("profiles/v148-session")
EXE = Path("build/v4-v148-session.exe")
VERSIONS = {147:session147.BASE,148:BASE}
SHAPES = (*session147.SHAPES[:-2],("boundedValues",9,4,256),("combine",16,256,1))


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--eight-chunks")+1
    args[at:at] = ["--bounded-values","--prompt-filter"]
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if "eight_window::" in symbol or "RouteGroups<(int)2048>" in symbol:
        return session147.classify(symbol,x,y,z)
    return session137.classify(symbol,x,y,z)


def save(name,rows):
    write(148,name,rows)


def export():
    prev = session147.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values","eight_chunks","bounded_values","prompt_filter"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    assert "signed_prompt=1" not in log
    session147.save_turns(log,save)
    save("products",list(products(BASE,148)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("pairedValues",17,4,256),SHAPES[-1]))))


def check():
    session131.compare_profiles(147,148,BINARY,VERSIONS,("pairedValues",17),("boundedValues",9),filter_rows=True,schedule=plan,batch=2048)
    session137.check_selection(148)
    compare_windows(148)


def compare_windows(version,control=147):
    assert read(B/f"v{version}-checks.csv")==read(B/f"v{control}-checks.csv")
    ref = read(B/f"v{control}-profile-turns.csv")
    for a,b in zip(ref,read(B/f"v{version}-profile-turns.csv"),strict=True):
        assert all(a[k]==b[k] for k in a if k!="free")
        assert int(b["free"])>=640*2**20
    for a,b in zip(read(B/f"v{control}-products.csv"),read(B/f"v{version}-products.csv"),strict=True):
        assert all(a[k]==b[k] for k in a if k!="elapsed_ns")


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
