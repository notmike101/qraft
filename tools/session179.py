"""Profile signed Q8 with four folded reduction stages on a fresh eight-chunk review."""
from pathlib import Path
import subprocess
import sys

from isa179 import BINARY, NATIVE
from tiles94 import save as write
import session142
from isa147 import BINARY as CONTROL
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
BASE = Path("profiles/v179-session")
EXE = Path("build/v4-v179-session.exe")
VERSIONS = {147:session147.BASE,179:BASE}
SHAPES = tuple(("signedFold",x,y,z) if name=="zippedPrompt" else (name,x,y,z)
               for name,x,y,z in session147.SHAPES)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--eight-chunks")+1
    args[at:at] = ["--parity-prompt"]
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if "signed_fold::signedFold<" in symbol:
        assert x==4 and y==16 and z in (192,128,32)
        return "q8"
    if "eight_window::" in symbol or "RouteGroups<(int)2048>" in symbol:
        return session147.classify(symbol,x,y,z)
    return session142.classify(symbol,x,y,z)


def save(name,rows):
    write(179,name,rows)


def export():
    prev = session147.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values","eight_chunks","parity_prompt"))
    assert "signed_prompt=1" not in log and "stream_narrow=1" not in log
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    assert "bounded_values=1" not in log and "prompt_filter=1" not in log
    session147.save_turns(log,save)
    save("products",list(products(BASE,179)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("pairedValues",17,4,256),SHAPES[-1]))))


def check():
    session131.compare_profiles(147,179,BINARY,VERSIONS,("pairedValues",17),("pairedValues",17),schedule=plan,batch=2048)
    session142.check_projections(179,147,"signedFold")
    # v147 and v179 have independently pinned executables. The two
    # audits below must match exactly across both builds.
    control = read(B/"v147-checks.csv")
    current = read(B/"v179-checks.csv")
    assert control[0]["sha256"]==CONTROL and current[0]["sha256"]==BINARY
    assert current[1:]==control[1:] and [r["item"] for r in current]==["engine","routes","draws"]
    for a,b in zip(read(B/"v147-profile-turns.csv"),read(B/"v179-profile-turns.csv"),strict=True):
        assert all(a[k]==b[k] for k in a if k!="free")
        assert int(b["free"])>=640*2**20
    for a,b in zip(read(B/"v147-targets.csv"),read(B/"v179-targets.csv"),strict=True):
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
