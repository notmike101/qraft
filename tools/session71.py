"""Check full swept expert activations and all four verification traces against v69."""
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys

from opening58 import digest, process, sweeps
from fusion71 import save
from session59 import extract_targets, idle, record, verify_trace
from session61 import exclusive_time
from session63 import audit
from session69 import DRAWS as PRIOR, ROUTES as PRIOR_ROUTES, check as check_trace
from trials69 import PAIRS
from trials62 import validate
from sweep69 import plan

SOURCE = "agent69-cache-four69"
BASE = Path("profiles/v71-session")
EXE = Path("build/v4-v71-session.exe")
NATIVE = Path("build/fusion71/spec150.exe")
BINARY = "e0aad668b43bd4b48c0298caf3c15aca5f039097ddf54c175d76f73d9c80f473"
DRAWS = BASE.with_suffix(".csv")
ROUTES = BASE.with_suffix(".bin")


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--four-chunks")+1,"--fused-panel")
    return [*args,"--audit-draws",str(DRAWS),"--audit-prefill",str(ROUTES)]


def capture():
    idle()
    validate(SOURCE,True,True,PAIRS)
    record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE)


def export():
    rows = validate(SOURCE,True,True,PAIRS)
    live,checks = audit(rows,PRIOR,DRAWS)
    assert DRAWS.read_bytes()==PRIOR.read_bytes()
    assert len(ROUTES.read_bytes())==192574*40*8 and ROUTES.read_bytes()==PRIOR_ROUTES.read_bytes()
    save("audit",checks)
    save("checks",[dict(item=key,sha256=digest(path.read_bytes()),size=path.stat().st_size) for key,path in
                   (("engine",EXE),("routes",ROUTES),("draws",DRAWS))])
    uri = BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        log = verify_trace(db,SOURCE,BINARY,EXE,BASE,__file__,options(),schedule=plan(True))
        assert "fused_panel=1" in log and "four_chunks=1" in log and "host_overlap=1" in log and "audit_prefill tokens=192574 bytes=61623680" in log
        stops = [dict(item.split("=") for item in line.split()) for line in log.splitlines() if line.startswith("run=")]
        for fresh,old in zip(stops,rows,strict=True):
            for key in ("seed","visible","eos","rounds","proposals","accepted","rollbacks","fallbacks"):
                assert int(fresh[key])==int(old[key])
            assert int(fresh["free"])>=640*2**20
        spans,shapes = sweeps(db,log)
        save("sweeps",spans)
        save("shapes",shapes)
        nodes = extract_targets(db,live,expected=2429)
        save("targets",nodes)
        save("verification",exclusive_time(db,nodes))


def check():
    check_trace(71,69,BINARY,fused=True)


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
