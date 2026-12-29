"""Profile paired attention values on a fresh four-turn review."""
from pathlib import Path
import subprocess
import sys

from isa131 import BINARY, NATIVE, save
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
BASE = Path("profiles/v131-session")
EXE = Path("build/v4-v131-session.exe")
VERSIONS = {117:session117.BASE,131:BASE}
SHAPES = (*session117.SHAPES,("pairedValues",17,4,256),("combine",16,256,1))


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--inject-mixer")+1,"--pair-values")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    return session114.classify(symbol.replace("pairedValues<","attendTile<"),x,y,z)


def export():
    prev = session117.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    save("products",list(products(BASE,131)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("attendTile",33,4,256),SHAPES[-1]))))


def check():
    compare_profiles(117,131,BINARY,VERSIONS,("attendTile",33),("pairedValues",17))


def compare_profiles(previous,version,binary,versions,control,candidate_shape,*,filter_rows=False,schedule=plan,batch=1536):
    check_trace(version,previous,binary,fused=True,schedule=schedule,batch=batch,compact_down=True,quad_gate=True)
    timeline71.check(versions,version)
    check_products(version)
    for a,b in zip(read(B/f"v{previous}-sweeps.csv"),read(B/f"v{version}-sweeps.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("start_token","chunks","d2d_copies","h2d_copies","h2d_bytes","d2d_bytes"))
        assert int(b["calls"])-int(a["calls"])==(10*int(a["chunks"]) if filter_rows else 0)
    for series,(name,x) in ((previous,control),(version,candidate_shape)):
        counts = read(B/f"v{series}-shapes.csv")
        alternatives = {"attendTile","pairedValues","quadValues","boundedValues"}-{name}
        assert not any(r["kernel"] in alternatives for r in counts)
        launches = [r for r in counts if r["kernel"]==name]
        assert sum(int(r["calls"]) for r in launches)==7510
        assert all([int(r[k]) for k in ("grid_x","grid_y","grid_z","block_x")]==
                   [x,4,256,256] for r in launches)
        assert sum(int(r["calls"]) for r in counts if r["kernel"]=="combine")==7510
    reference = read(B/f"v{version}-attention.csv")
    candidate = [r for r in read(B/f"v{version}-periods.csv") if r["kernel"] in (candidate_shape[0],"combine")]
    assert len(reference)==6
    for a,b in zip(reference,candidate,strict=True):
        assert a["phase"]==b["phase"] and (a["kernel"],b["kernel"]) in (
            (control[0],candidate_shape[0]),("combine","combine"))
        for r in (a,b):
            assert int(r["calls"])>0 and 0<int(r["p10_ns"])<=float(r["median_ns"])<=int(r["p90_ns"])
        print(a["phase"],a["kernel"],"median us",float(a["median_ns"])/1000,float(b["median_ns"])/1000)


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
