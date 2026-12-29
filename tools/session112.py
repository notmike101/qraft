"""Check the joint Q6_K path and the 4,750 complete routed windows."""
from pathlib import Path
import subprocess
import sys

from isa112 import BINARY, NATIVE, save
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import route_cost
import session85
import session105
from sweep76 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials105 import PAIRS

SOURCE = "agent105-cache-taps105"
BASE = Path("profiles/v112-session")
EXE = Path("build/v4-v112-session.exe")
VERSIONS = {105:session105.BASE,112:BASE}
# Some ten-second regions contain only Q5_K. Match equivalent shapes
# across layouts for the phase summaries. The window audit separates them.
SHAPES = (*session85.SHAPES[:-2],("gate32All",64,408,1),("down16All",128,816,1))
ALIASES = {"gateGrid":"gate32All","storeGrid":"gate32All","project":"down16All","foldedPair":"down16All"}


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--prompt-taps")+1,"--fold-q6")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if symbol.startswith("void quad_routes::storeGrid<"):
        assert x==64 and y in (408,256) and z==1
        return "gate_panel"
    if symbol.startswith("void compact_down::foldedPair<"):
        assert symbol.startswith("void compact_down::foldedPair<(int)14>(")
        assert (x,y,z)==(128,816,1)
        return "down"
    return session105.classify(symbol,x,y,z)


def export():
    prev = session105.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta","fold_q6"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log
    save("products",list(products(BASE,112)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("windows",list(route_cost.capture(BASE,112,True)))
    save("periods",list(shapes(BASE,SHAPES,ALIASES)))


def check():
    check_trace(112,105,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True,fold_q6=True)
    timeline71.check(VERSIONS,112)
    for a,b in zip(read(B/"v105-sweeps.csv"),read(B/"v112-sweeps.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("start_token","chunks","calls","d2d_copies","h2d_copies","h2d_bytes","d2d_bytes"))
    before = read(B/"v110-windows.csv")
    after = read(B/"v112-windows.csv")
    for a,b in zip(before,after,strict=True):
        assert all(a[k]==b[k] for k in ("start_token","ordinal","gate","down"))
    times = route_cost.verify(before),route_cost.verify(after,112,True)
    for pair in sorted(times[0]):
        control,test = [t[pair] for t in times]
        print(pair,"windows",control["windows"],"saved seconds (joined,gate,down)",
              *(round((control[k]-test[k])/1e9,6) for k in ("span","gate","down")))
    for down in (5,6):
        print("down",down,"total joined seconds",*(round(sum(v["span"] for pair,v in t.items()
              if pair[1]==down)/1e9,6) for t in times))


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
