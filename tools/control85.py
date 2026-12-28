"""Audit the completed prefill from the interrupted profile with the original gate."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import session84
import session82
import session85
import timeline71
from opening58 import B, digest, read, sweeps
from session59 import idle, record
from session85 import BINARY, NATIVE, SOURCE, PAIRS, save
from thermal69 import products, shapes
from trials62 import validate

BASE = Path("profiles/v85-control")
EXE = Path("build/v4-v85-control.exe")
CONTROL = "85-control"


def options():
    args = session85.options()
    args.remove("--quad-gate")
    args[-3] = str(BASE.with_suffix(".csv"))
    args[-1] = str(BASE.with_suffix(".bin"))
    assert args[-4::2]==["--audit-draws","--audit-prefill"]
    return args


def export():
    def write(name,rows):
        save("control-"+name,rows)
    assert digest(EXE.read_bytes())==BINARY
    assert json.loads(BASE.with_suffix(".args").read_bytes())==options()
    uri = BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        log, = [s for s, in db.execute("""SELECT s.value FROM ProcessStreams p
            JOIN StringIds s ON s.id=p.contentId WHERE s.value LIKE '%audit_prefill tokens=%'""")]
        assert "audit_prefill tokens=192574 bytes=61623680" in log
        assert "lean_reserve=1" in log and "anchor=unused " in log and "compact_down=1" in log
        assert "quad_gate=1" not in log and "agent_done=" not in log
        # Only the prefill finished. Do not count any reply from this process.
        write("failures",[session84.failure("profiled-control",log,BINARY)])
        spans,grids = sweeps(db,log)
        write("sweeps",spans)
        write("shapes",grids)
    routes = BASE.with_suffix(".bin").read_bytes()
    assert routes==session85.BASE.with_suffix(".bin").read_bytes()
    write("checks",[dict(item="routes",sha256=digest(routes),size=len(routes))])
    write("timeline",list(timeline71.compute({CONTROL:BASE},session85.classify)))
    write("periods",list(shapes(BASE,session82.SHAPES)))
    write("products",list(products(BASE,CONTROL)))


def check():
    failed, = read(B/"v85-control-failures.csv")
    assert failed["engine"]==BINARY and failed["phase"]=="end headroom"
    assert 0<int(failed["free"])<int(failed["required"])==640*2**20
    assert read(B/"v85-control-checks.csv")==[r for r in read(B/"v85-checks.csv") if r["item"]=="routes"]
    for version in (CONTROL,"85"):
        spans = read(B/f"v{version}-sweeps.csv")
        records = [r for r in read(B/f"v{version}-timeline.csv") if r["version"]==version]
        assert len(spans)==3
        for span,other in zip(spans,read(B/"v85-sweeps.csv"),strict=True):
            assert all(span[k]==other[k] for k in ("start_token","chunks","h2d_bytes","d2d_bytes"))
            rows = [r for r in records if r["start_token"]==span["start_token"]]
            for key in ("calls","summed_ns"):
                assert sum(int(r[key]) for r in rows)==int(span[key])
            assert sum(int(r["wall_ns"]) for r in rows)==int(span["span_ns"])
            assert sum(int(r["with_h2d_ns"]) for r in rows)==int(span["h2d_ns"])
            count = {r["family"]:int(r["calls"]) for r in rows}
            windows = int(span["chunks"])//6*38
            assert count["gate_panel"]==windows*(6 if version==CONTROL else 7)
            assert count["down"]==3*windows and count["route_lists"]==2*windows
        for family in ("gate_panel","down","q8","no_kernel","all"):
            ns = sum(int(r["wall_ns"]) for r in records if family in ("all",r["family"]))
            print(version,family,round(ns/1e9,5))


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
