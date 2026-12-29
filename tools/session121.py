"""Measure all routed windows with the 24-route gate enabled."""
from pathlib import Path
import subprocess
import sys

import route_cost
from isa121 import BINARY, NATIVE, save
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import session114
import session117
from sweep76 import plan
from thermal69 import check_products, products, shapes
import timeline71
from trials62 import validate
from trials117 import PAIRS

SOURCE = "agent117-cache-inject117"
BASE = Path("profiles/v121-session")
EXE = Path("build/v4-v121-session.exe")
VERSIONS = {117:session117.BASE,121:BASE}
SHAPES = session117.SHAPES


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--inject-mixer")+1,"--triple-gate")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if "triple_gate::" in symbol:
        assert "triple_gate::group(" in symbol or "triple_gate::residual<" in symbol
        return "gate_panel"
    return session114.classify(symbol,x,y,z)


def export():
    prev = session117.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","triple_gate"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    save("products",list(products(BASE,121)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("control",list(route_cost.capture(prev,117)))
    save("windows",list(route_cost.capture(BASE,121,triple=True)))
    save("periods",list(shapes(BASE,SHAPES)))


def check():
    check_trace(121,117,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True,triple_gate=True)
    timeline71.check(VERSIONS,121)
    check_products(121)
    control = read(B/"v121-control.csv")
    candidate = read(B/"v121-windows.csv")
    route_cost.verify(control,117)
    route_cost.verify(candidate,121,triple=True)
    for a,b in zip(control,candidate,strict=True):
        assert all(a[k]==b[k] for k in ("start_token","ordinal","gate","down"))
    for a,b in zip(read(B/"v117-sweeps.csv"),read(B/"v121-sweeps.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("start_token","chunks","d2d_copies","h2d_copies","h2d_bytes","d2d_bytes"))
        assert int(b["calls"])-int(a["calls"])==int(a["chunks"])//6*38
    fields = (("group",),("gate24","gate16","gate8"),("gate32",),("down16","down8","down4"),("span",))
    print("v117 minus v121, summed list, residual, quad, down and joined seconds")
    for pair in ((4,5),(4,6),(5,6),None):
        def costs(rows):
            data = [r for r in rows if not pair or (int(r["gate"]),int(r["down"]))==pair]
            return [sum(int(r.get(k+"_ns",0)) for k in stage for r in data) for stage in fields]
        print(pair,*(round((x-y)/1e9,6) for x,y in zip(costs(control),costs(candidate),strict=True)))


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
