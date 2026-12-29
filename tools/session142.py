"""Profile signed Q8 projections on a fresh four-turn review."""
from pathlib import Path
import subprocess
import sys

from isa142 import BINARY, NATIVE, save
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
BASE = Path("profiles/v142-session")
EXE = Path("build/v4-v142-session.exe")
VERSIONS = {131:session131.BASE,142:BASE}
SHAPES = tuple(("product",x,y,z) if name=="zippedPrompt" and (x,y,z) in
               ((4,16,192),(4,16,128),(4,16,32)) else (name,x,y,z)
               for name,x,y,z in session131.SHAPES)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--pair-values")+1
    args[at:at] = ["--signed-prompt"]
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if "byte_q8::product<" in symbol:
        assert x==4 and y==16 and z in (192,128,32)
        return "q8"
    return session131.classify(symbol,x,y,z)


def export():
    prev = session131.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values","signed_prompt"))
    assert "bounded_values=1" not in log and "prompt_filter=1" not in log
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    save("products",list(products(BASE,142)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("pairedValues",17,4,256),SHAPES[-1]))))


def check():
    session131.compare_profiles(131,142,BINARY,VERSIONS,("pairedValues",17),("pairedValues",17))
    check_projections(142)


def check_projections(version,control=131,kernel="product"):
    counts = read(B/f"v{version}-shapes.csv")
    for s in read(B/f"v{version}-sweeps.csv"):
        part = [r for r in counts if r["start_token"]==s["start_token"] and r["kernel"]==kernel]
        assert len(part)==3
        for z,n in ((192,30),(128,10),(32,40)):
            row, = (r for r in part if int(r["grid_z"])==z)
            assert int(row["calls"])==n*int(s["chunks"])
            assert (int(row["grid_x"]),int(row["grid_y"]),int(row["block_x"]))==(4,16,128)
    for row,old in zip(read(B/f"v{version}-products.csv"),read(B/f"v{control}-products.csv"),strict=True):
        assert all(row[k]==old[k] for k in ("start_token","inputs","outputs","calls","rows","products"))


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
