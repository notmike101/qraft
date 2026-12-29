"""Verify lane-packed recurrent preparation and the first-to-last step intervals."""
from pathlib import Path
import subprocess
import sys

from isa108 import BINARY, NATIVE, save
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import session85
import session105
from sweep76 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials105 import PAIRS

SOURCE = "agent105-cache-taps105"
BASE = Path("profiles/v108-session")
EXE = Path("build/v4-v108-session.exe")
VERSIONS = {105:session105.BASE,108:BASE}
SHAPES = tuple(("reader",x,y,z) if k=="deltaGroup" else (k,x,y,z) for k,x,y,z in session85.SHAPES)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--prompt-taps")+1,"--lane-delta")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if symbol.startswith("void lane_delta::producer<"):
        assert symbol.startswith("void lane_delta::producer<(int)4, (bool)0, (bool)0>("),symbol
        assert (x,y,z)==(64,256,1)
        return "prompt_taps"
    if symbol.startswith("void lane_delta::reader<"):
        assert symbol.startswith("void lane_delta::reader<(int)4, (bool)0, (int)8>("),symbol
        assert (x,y,z)==(256,1,1)
        return "recurrence"
    return session105.classify(symbol,x,y,z)


def export():
    prev = session105.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta","lane_delta"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    save("products",list(products(BASE,108)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("joined",list(session105.joined(VERSIONS,classify)))
    save("periods",list(shapes(BASE,SHAPES)))


def check():
    check_trace(108,105,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True)
    session105.check_intervals(VERSIONS,108,105)
    rows = read(B/"v108-shapes.csv")
    assert not any(r["kernel"] in ("deltaGroup","prepareJournal") for r in rows)
    for span in read(B/"v108-sweeps.csv"):
        for key in ("producer","reader"):
            row, = [r for r in rows if r["kernel"]==key and r["start_token"]==span["start_token"]]
            assert int(row["calls"])==30*int(span["chunks"]) and int(row["block_x"])==128
    assert [r for r in read(B/"v108-joined.csv") if r["version"]=="105"]==[
        r for r in read(B/"v105-joined.csv") if r["version"]=="105"]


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
