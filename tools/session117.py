"""Measure only the 30,040 post-attention mixers in the real review."""
from pathlib import Path
import subprocess
import sys

import inject_cost
from isa117 import BINARY, NATIVE, save
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import session114
from sweep76 import plan
from thermal69 import check_products, products, shapes
import timeline71
from trials62 import validate
from trials114 import PAIRS

SOURCE = "agent114-cache-mix114"
BASE = Path("profiles/v117-session")
EXE = Path("build/v4-v117-session.exe")
VERSIONS = {114:session114.BASE,117:BASE}
SHAPES = (*session114.SHAPES,("injectPacked",256,1,1))


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--fold-mixer")+1,"--inject-mixer")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def export():
    prev = session114.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    save("products",list(products(BASE,117)))
    save("timeline",list(timeline71.compute(VERSIONS,session114.classify,by_grid=True)))
    save("windows",list(inject_cost.capture(BASE,117,True)))
    save("periods",list(shapes(BASE,SHAPES)))


def check():
    check_trace(117,114,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True)
    timeline71.check(VERSIONS,117)
    check_products(117)
    inject_cost.check()
    current = read(B/"v117-windows.csv")
    assert len(current)==9
    for a,b in zip(read(B/"v114-sweeps.csv"),read(B/"v117-sweeps.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("start_token","chunks","d2d_copies","h2d_copies","h2d_bytes","d2d_bytes"))
        n = 40*int(b["chunks"])
        assert int(a["calls"])-int(b["calls"])==n
        def at_token(rows):
            return [r for r in rows if r["start_token"]==b["start_token"]]
        rows = at_token(current)
        before = at_token(read(B/"v116-windows.csv"))
        assert tuple(r["stage"] for r in rows)==inject_cost.stages(True)
        counts = {r["kernel"]:r for r in at_token(read(B/"v117-shapes.csv"))}
        assert int(counts["inject"]["calls"])==int(counts["normalize"]["calls"])==n
        for r in rows:
            assert int(r["calls"])==n and 0<int(r["alone_ns"])<=int(r["exclusive_ns"])<=int(r["summed_ns"])
            ref = counts[r["stage"]]
            if r["stage"]=="injectPacked":
                assert int(ref["calls"])==n and ref["elapsed_ns"]==r["summed_ns"]
                assert r["handoff_ns"]==r["overlap_ns"]=="0"
            else:
                assert int(ref["calls"])==2*n and int(ref["elapsed_ns"])>int(r["summed_ns"])
        assert int(rows[0]["complete_ns"])>=sum(int(r["exclusive_ns"]) for r in rows)
        def saving(key,inputs,outputs):
            return round((sum(int(r[key] or 0) for r in inputs)-sum(int(r[key] or 0) for r in outputs))/1e9,6)
        print(b["start_token"],"saved injection+norm exclusive, full mixer exclusive, full span, sweep s",
              saving("exclusive_ns",before[:2],rows[:1]),saving("exclusive_ns",before,rows),
              saving("complete_ns",before,rows),saving("span_ns",[a],[b]))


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
