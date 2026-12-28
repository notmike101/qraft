"""Validate the live sweep, all routed decisions and the full speculative review."""
from contextlib import closing
import csv
import sqlite3
from pathlib import Path
import subprocess
import sys

import account74
import session82
import session84
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
import session74
from sweep76 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials82 import PAIRS

SOURCE = "agent82-cache-compact82"
FIRST = Path("profiles/v85-session")
BASE = Path("profiles/v85-flush")
EXE = Path("build/v4-v85-flush.exe")
NATIVE = Path("build/quad85/spec150.exe")
BINARY = "e37f2f588519c8a7ef41211ca01b2c30bfb2561b11169062aeb7ae4212b7bfc0"
VERSIONS = {82:session82.BASE,85:BASE}


SHAPES = (*account74.SHAPES[:-2],("gateGrid",64,408,1),("project",128,816,1))


def save(name,rows):
    with (B/f"v85-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def classify(symbol):
    # The compact list kernel belongs to gate_panel in both builds.
    if "quad_routes::" in symbol:
        assert "gateGrid<" in symbol or "quad_routes::group(" in symbol,symbol
        return "gate_panel"
    return session82.classify(symbol)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--compact-down")+1
    args[at:at] = ["--lean-reserve","--quad-gate"]
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def guard():
    # Preserve the profiler failure separately from all successful trials.
    uri = FIRST.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        log, = [s for s, in db.execute("""SELECT s.value FROM ProcessStreams p
            JOIN StringIds s ON s.id=p.contentId WHERE s.value LIKE '%headroom_free_bytes=%'""")]
    assert digest(Path("build/v4-v85-session.exe").read_bytes())==BINARY
    assert digest(FIRST.with_suffix(".bin").read_bytes())==digest(session82.BASE.with_suffix(".bin").read_bytes())
    assert "agent_done=2 " in log and "agent_done=3 " not in log
    assert "anchor=unused " in log and "quad_gate=1" in log
    return session84.failure("profiled-review",log,BINARY)


def export():
    save("failures",[guard()])
    expected = plan(True)
    log = session74.audit_session(SOURCE,PAIRS,session82.BASE.with_suffix(".csv"),
                                  session82.BASE.with_suffix(".bin"),
                                  BINARY,EXE,BASE,__file__,options(),expected,save)
    assert "lean_reserve=1" in log.splitlines() and "anchor=unused " in log
    assert "quad_gate=1" in log.splitlines()
    assert "compact_down=1" in log.splitlines()
    assert "drain_sweep=1" in log.splitlines()
    assert expected.logs["draft_shadow="][0] in log.splitlines()
    save("timeline",list(timeline71.compute(VERSIONS,classify)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("products",list(products(BASE,85)))


def check():
    failed, = read(B/"v85-failures.csv")
    assert failed["engine"]==BINARY and failed["phase"]=="end headroom"
    assert 0<int(failed["free"])<int(failed["required"])==640*2**20
    check_trace(85,82,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True)
    account74.check(VERSIONS,85,((82,6),(85,6)),compact_down=(82,85),quad_gate=(85,))
    for version in VERSIONS:
        spans = read(B/f"v{version}-sweeps.csv")
        assert len(spans)==3
        assert sum(int(r["chunks"]) for r in spans)==751
        for r in spans:
            assert int(r["h2d_copies"])==16
            assert int(r["h2d_bytes"])==15*486539264+int(r["chunks"])*256*2308
        assert sum(int(r["d2d_bytes"]) for r in spans)==sum(
            int(r["d2d_bytes"]) for r in read(B/"v82-sweeps.csv"))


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
