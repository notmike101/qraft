"""Profile mixed eight- and six-chunk expert dispatch on a fresh four-turn review."""
from pathlib import Path
import subprocess
import sys

from isa147 import BINARY, NATIVE, save
from opening58 import B, digest, process, read
from session59 import idle, record
from session74 import audit_session
import session131
from session69 import check as check_trace
from sweep147 import plan
from thermal69 import check_products, products, shapes
import timeline71
from trials62 import validate
from trials131 import PAIRS

SOURCE = "agent131-cache-values131"
BASE = Path("profiles/v147-session")
EXE = Path("build/v4-v147-session.exe")
VERSIONS = {131:session131.BASE,147:BASE}
SHAPES = tuple((name,x,{408:536,816:1072}.get(y,y),z) for name,x,y,z in session131.SHAPES)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--pair-values")+1
    args[at:at] = ["--eight-chunks"]
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if "eight_window::project<" in symbol:
        return "down"
    if "eight_window::" in symbol:
        assert "gateGrid<" in symbol or "eight_window::group(" in symbol,symbol
        return "gate_panel"
    return session131.classify(symbol.replace("RouteGroups<(int)2048>","RouteGroups<(int)1536>"),x,y,z)


def save_turns(log,write=save):
    fields = "run seed visible eos rounds proposals accepted rollbacks fallbacks free".split()
    rows = []
    for line in log.splitlines():
        if line.startswith("run="):
            items = dict(part.split("=",1) for part in line.split())
            rows.append({key:int(items[key]) for key in fields})
    write("profile-turns",rows)


def export():
    prev = session131.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values","eight_chunks"))
    assert "signed_prompt=1" not in log
    assert "bounded_values=1" not in log and "prompt_filter=1" not in log
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    save_turns(log)
    save("products",list(products(BASE,147)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("pairedValues",17,4,256),SHAPES[-1]))))


def check():
    check_trace(147,131,BINARY,fused=True,schedule=plan,batch=2048,compact_down=True,quad_gate=True)
    timeline71.check(VERSIONS,147)
    check_products(147)
    for key in ("chunks","h2d_copies","h2d_bytes","d2d_bytes"):
        assert len({sum(int(r[key]) for r in read(B/f"v{v}-sweeps.csv")) for v in VERSIONS})==1,key
    targets = read(B/"v147-targets.csv")
    turns = read(B/"v147-profile-turns.csv")
    assert len(turns)==4
    for i,(row,tokens) in enumerate(zip(turns,(1536,612,1185,1182),strict=True)):
        assert (int(row["run"]),int(row["seed"]),int(row["visible"]),int(row["eos"]))==(i,16+i,tokens,int(i>0))
        assert sum(int(r["turn"])==i for r in targets)==int(row["rounds"])
        assert int(row["free"])>=640*2**20 and int(row["fallbacks"])==0
    assert sum(int(r["accepted"]) for r in turns)==2085
    assert sum(int(r["proposals"]) for r in turns)==3012
    assert sum(int(r["rollbacks"]) for r in turns)==615
    counts = read(B/"v147-shapes.csv")
    assert sum(int(r["calls"]) for r in counts if r["kernel"]=="pairedValues")==7510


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
