"""Profile signed Q8 conversion with eight-chunk windows on a fresh four-turn review."""
from pathlib import Path
import subprocess
import sys

from isa161 import BINARY, NATIVE
from tiles94 import save as write
import session142
from session148 import compare_windows
import session147
import session161
from opening58 import B, digest, process, read
from session59 import idle, record
from session74 import audit_session
import session131
from sweep147 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials161 import PAIRS

SOURCE = "agent161-cache-stream161"
BASE = Path("profiles/v169-session")
EXE = Path("build/v4-v169-session.exe")
VERSIONS = {161:session161.BASE,169:BASE}
SHAPES = tuple(("product",x,y,z) if name=="zippedPrompt" else (name,x,y,z)
               for name,x,y,z in session147.SHAPES)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--stream-narrow")+1
    assert args[at-2]=="--eight-chunks" and "--signed-prompt" not in args
    args[at:at] = ["--signed-prompt"]
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if "eight_window::" in symbol or "RouteGroups<(int)2048>" in symbol:
        return session147.classify(symbol,x,y,z)
    return session142.classify(symbol,x,y,z)


def save(name,rows):
    write(169,name,rows)


def export():
    prev = session161.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values","eight_chunks","stream_narrow","signed_prompt"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    assert "bounded_values=1" not in log and "prompt_filter=1" not in log
    session147.save_turns(log,save)
    save("products",list(products(BASE,169)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("pairedValues",17,4,256),SHAPES[-1]))))


def check():
    session131.compare_profiles(161,169,BINARY,VERSIONS,("pairedValues",17),("pairedValues",17),schedule=plan,batch=2048)
    session142.check_projections(169,161)
    compare_windows(169,161)
    for a,b in zip(read(B/"v161-targets.csv"),read(B/"v169-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))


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
