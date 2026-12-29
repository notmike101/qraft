"""Check 60,080 complete folded mixers against the packed v105 path."""
from pathlib import Path
import subprocess
import sys

from isa114 import BINARY, NATIVE, save
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import session89
import session85
import session105
from sweep76 import plan
from thermal69 import check_products, products, shapes
import timeline71
from trials62 import validate
from trials105 import PAIRS

SOURCE = "agent105-cache-taps105"
BASE = Path("profiles/v114-session")
EXE = Path("build/v4-v114-session.exe")
VERSIONS = {105:session105.BASE,114:BASE}
SHAPES = (*session85.SHAPES,("downActivated",1,32,17),("upCombined",512,16,1))


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--prompt-taps")+1,"--fold-mixer")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def mixer_family(symbol):
    if "packed_norm::downActivated(" in symbol:
        return "activated_down"
    if "packed_norm::upCombined(" in symbol:
        return "combined_up"
    return session89.mixer_family(symbol)


def classify(symbol,x,y,z):
    if "packed_norm::downActivated(" in symbol or "packed_norm::upCombined(" in symbol:
        return "q8"
    return session105.classify(symbol,x,y,z)


def export():
    prev = session105.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta","fold_mixer"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    save("products",list(products(BASE,114)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("mixer",list(timeline71.compute(VERSIONS,mixer_family)))
    save("periods",list(shapes(BASE,SHAPES)))


def check():
    check_trace(114,105,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True)
    timeline71.check(VERSIONS,114)
    check_products(114)
    stages = {105:{"packed","low","act_pack","up","packed_mix"},
              114:{"packed","activated_down","combined_up"}}
    data = read(B/"v114-mixer.csv")
    count = 0
    for a,b in zip(read(B/"v105-sweeps.csv"),read(B/"v114-sweeps.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("start_token","chunks","d2d_copies","h2d_copies","h2d_bytes","d2d_bytes"))
        n = 80*int(a["chunks"])
        assert int(a["calls"])-int(b["calls"])==2*n
        for v,span in ((105,a),(114,b)):
            rows = [r for r in data if int(r["version"])==v and r["start_token"]==span["start_token"]]
            count += len(rows)
            assert len(rows)==len({r["family"] for r in rows})
            assert {r["family"] for r in rows}-{"other","concurrent_kernels","no_kernel"}==stages[v]
            mixer = [r for r in rows if r["family"] in stages[v]]
            assert all(int(r["calls"])==n and 0<int(r["wall_ns"])<=int(r["summed_ns"]) for r in mixer)
            for r in rows:
                assert int(r["wall_ns"])==int(r["alone_ns"])+int(r["with_copy_ns"])
                assert 0<=int(r["with_h2d_ns"])<=int(r["with_copy_ns"])
            for k,total in (("calls","calls"),("summed_ns","summed_ns"),("wall_ns","span_ns"),
                            ("with_h2d_ns","h2d_ns")):
                assert sum(int(r[k]) for r in rows)==int(span[total])
            print(v,span["start_token"],"mixer summed, exclusive and alone s",
                  *(round(sum(int(r[k]) for r in mixer)/1e9,6) for k in ("summed_ns","wall_ns","alone_ns")))
    assert count==len(data)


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
