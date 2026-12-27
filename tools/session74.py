"""Check six-chunk expert routing and four turns of speculative verification against v71."""
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys

from opening58 import digest, process, sweeps
from sweep74 import plan, save
from session59 import extract_targets, idle, record, verify_trace
from session61 import exclusive_time
from session63 import audit
from session71 import DRAWS as PRIOR, ROUTES as PRIOR_ROUTES
from session69 import check as check_trace
from trials71 import PAIRS
from trials62 import validate

SOURCE = "agent71-cache-fused71"
BASE = Path("profiles/v74-session")
EXE = Path("build/v4-v74-session.exe")
NATIVE = Path("build/six74/spec150.exe")
BINARY = "7ca24df4080239a130479ebb44ac34b375b694d9b7932df0c88e4e3a5daabd02"
DRAWS = BASE.with_suffix(".csv")
ROUTES = BASE.with_suffix(".bin")


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--fused-panel")+1
    args[at:at] = ["--retire-prefill","--six-chunks"]
    return [*args,"--audit-draws",str(DRAWS),"--audit-prefill",str(ROUTES)]


def capture():
    idle()
    validate(SOURCE,True,True,PAIRS)
    record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE)


def audit_session(source,pairs,prior_draws,prior_routes,sha,exe,base,script,args,schedule,write):
    rows = validate(source,True,True,pairs)
    draws,routes = base.with_suffix(".csv"),base.with_suffix(".bin")
    live,checks = audit(rows,prior_draws,draws)
    assert draws.read_bytes()==prior_draws.read_bytes()
    assert routes.stat().st_size==192574*40*8 and routes.read_bytes()==prior_routes.read_bytes()
    write("audit",checks)
    write("checks",[dict(item=key,sha256=digest(path.read_bytes()),size=path.stat().st_size) for key,path in
                    (("engine",exe),("routes",routes),("draws",draws))])
    uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        log = verify_trace(db,source,sha,exe,base,script,args,schedule=schedule)
        assert "fused_panel=1" in log and "four_chunks=1" in log and "host_overlap=1" in log and "audit_prefill tokens=192574 bytes=61623680" in log
        assert "six_chunks=1" in log and "retire_prefill=1" in log and "retire_prefill count=" in log
        stops = [dict(item.split("=") for item in line.split()) for line in log.splitlines() if line.startswith("run=")]
        for fresh,old in zip(stops,rows,strict=True):
            for key in ("seed","visible","eos","rounds","proposals","accepted","rollbacks","fallbacks"):
                assert int(fresh[key])==int(old[key])
            assert int(fresh["free"])>=640*2**20
        spans,shapes = sweeps(db,log)
        write("sweeps",spans)
        write("shapes",shapes)
        nodes = extract_targets(db,live,expected=2429)
        write("targets",nodes)
        write("verification",exclusive_time(db,nodes))
    return log


def export():
    audit_session(SOURCE,PAIRS,PRIOR,PRIOR_ROUTES,BINARY,EXE,BASE,__file__,options(),plan(True),save)


def check():
    check_trace(74,71,BINARY,fused=True,schedule=plan,batch=1536)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        capture()
    elif sys.argv[1:]==["export"]:
        export()
        check()
    else:
        assert len(sys.argv)==1
        check()
