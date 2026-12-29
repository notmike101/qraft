"""Profile four-component attention on a fresh four-turn review."""
from pathlib import Path
import subprocess
import sys

from isa137 import BINARY, NATIVE, save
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
BASE = Path("profiles/v137-session")
EXE = Path("build/v4-v137-session.exe")
VERSIONS = {131:session131.BASE,137:BASE}
SHAPES = (*session131.SHAPES[:-2],("boundedValues",9,4,256),("combine",16,256,1))


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--pair-values")+1
    args[at:at] = ["--bounded-values","--prompt-filter"]
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if "boundedValues(" in symbol:
        assert (x,y,z)==(9,4,256)
        return "attention"
    if "short_list::compact<" in symbol or ("parallelSelect<" in symbol and "short_list::Status" in symbol):
        assert (x,y,z)==(256,1,1)
        return "select"
    return session131.classify(symbol,x,y,z)


def export():
    prev = session131.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values","bounded_values","prompt_filter"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    save("products",list(products(BASE,137)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("pairedValues",17,4,256),SHAPES[-1]))))


def check():
    session131.compare_profiles(131,137,BINARY,VERSIONS,("pairedValues",17),("boundedValues",9),filter_rows=True)
    check_selection(137)


def check_selection(version):
    counts = read(B/f"v{version}-shapes.csv")
    for s in read(B/f"v{version}-sweeps.csv"):
        part = [r for r in counts if r["start_token"]==s["start_token"]]
        for name,block in (("compact",512),("parallelSelect",256)):
            group = [r for r in part if r["kernel"]==name]
            assert sum(int(r["calls"]) for r in group)==10*int(s["chunks"])
            assert all([int(r[k]) for k in ("grid_x","grid_y","grid_z","block_x")]==
                       [256,1,1,block] for r in group)
    timeline = read(B/f"v{version}-timeline.csv")
    for name,n in (("select",15020),("attention",7510)):
        assert sum(int(r["calls"]) for r in timeline if int(r["version"])==version and r["family"]==name)==n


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
