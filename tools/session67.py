"""Audit eight-head sparse attention separately from unprofiled timings."""
from collections import Counter
from contextlib import closing
import csv
from pathlib import Path
import sqlite3
import subprocess
import sys

from opening58 import B, WIDTHS, digest, process, read, sweeps
from session59 import extract_targets, idle, record, verify_trace
from session61 import exclusive_time
from session63 import audit
from session66 import DRAWS as PRIOR, ROUTES as PRIOR_ROUTES
from trials66 import validate

SOURCE = "agent66-cache-group66"
BASE = Path("profiles/v67-session")
EXE = Path("build/v4-v67-session.exe")
NATIVE = Path("build/split67/spec150.exe")
BINARY = "bb73a04fc4d982626ca853cd4db3cfc0f46e13052aa0f188a812b651955950fb"
DRAWS = BASE.with_suffix(".csv")
ROUTES = BASE.with_suffix(".bin")


def save(name, rows):
    with (B/f"v67-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--group-delta")+1,"--eight-heads")
    return [*args,"--audit-draws",str(DRAWS),"--audit-prefill",str(ROUTES)]


def capture():
    idle()
    validate(SOURCE,True,True)
    record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE)


def export():
    rows = validate(SOURCE,True,True)
    live,checks = audit(rows,PRIOR,DRAWS)
    assert DRAWS.read_bytes()==PRIOR.read_bytes()
    assert len(ROUTES.read_bytes())==192574*40*8 and ROUTES.read_bytes()==PRIOR_ROUTES.read_bytes()
    save("audit",checks)
    save("checks",[dict(item=key,sha256=digest(path.read_bytes()),size=path.stat().st_size) for key,path in
                   (("engine",EXE),("routes",ROUTES),("draws",DRAWS))])
    uri = BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        log = verify_trace(db,SOURCE,BINARY,EXE,BASE,__file__,options())
        assert "eight_heads=1" in log and "audit_prefill tokens=192574 bytes=61623680" in log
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
    assert read(B/"v67-audit.csv")==read(B/"v66-audit.csv")
    native,routes,draws = read(B/"v67-checks.csv")
    assert native["sha256"]==BINARY
    assert routes["sha256"]==read(B/"v66-checks.csv")[1]["sha256"] and int(routes["size"])==61623680
    assert draws==read(B/"v66-checks.csv")[2]
    reference = Counter()
    for version in (66,67):
        spans = read(B/f"v{version}-sweeps.csv")
        shapes = read(B/f"v{version}-shapes.csv")
        assert [int(r["chunks"]) for r in spans]==[269,248,171,63]
        counts,parts = Counter(),Counter()
        for phase in spans:
            group = [r for r in shapes if r["start_token"]==phase["start_token"]]
            assert sum(int(r["calls"]) for r in group)==int(phase["calls"])
            assert sum(int(r["elapsed_ns"]) for r in group)==int(phase["summed_ns"])
            assert int(phase["h2d_ns"])==int(phase["h2d_outside_ns"])+int(phase["h2d_overlap_ns"])
            assert int(phase["span_ns"])==sum(int(phase[k]) for k in
                ("busy_ns","h2d_outside_ns","other_copy_only_ns","neither_ns"))
            tiles = [r for r in group if r["kernel"]=="attendTile"]
            r, = tiles
            assert (int(r["grid_x"]),int(r["grid_y"]),int(r["grid_z"]))==(33,4 if version==66 else 2,256)
            assert int(r["block_x"])==256 and int(r["calls"])==10*int(phase["chunks"])
            print(version,phase["start_token"],"tiles, span s",round(int(r["elapsed_ns"])/1e9,5),
                  round(int(phase["span_ns"])/1e9,5))
            for r in group:
                parts[r["kernel"]] += int(r["elapsed_ns"])
                if r["kernel"]!="attendTile":
                    counts[tuple(r[k] for k in ("start_token","kernel","grid_x","grid_y","grid_z","block_x"))] += int(r["calls"])
        if version==66:
            reference = counts
        else:
            assert reference==counts
        print(version,"summed GPU s",[(k,round(v/1e9,4)) for k,v in parts.most_common(9)])
        print("sweeps",{k:round(sum(int(r[k]) for r in spans)/1e9,4) for k in
                       ("span_ns","busy_ns","h2d_ns","h2d_outside_ns","host_gather_ns","h2d_bytes","d2d_bytes")})
    targets = read(B/"v67-targets.csv")
    kernels = read(B/"v67-verification.csv")
    prior = read(B/"v66-verification.csv")
    assert len(targets)==2429
    for a,b in zip(targets,read(B/"v66-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))
    for width in WIDTHS:
        parts = [r for r in kernels if int(r["width"])==width]
        rounds = [r for r in targets if int(r["width"])==width]
        assert sum(int(r["calls"]) for r in parts)==sum(int(r["nodes"]) for r in rounds)
        assert sum(int(r["exclusive_ns"]) for r in parts)==sum(int(r["busy_ns"]) for r in rounds)
        for v,records in ((66,prior),(67,kernels)):
            item, = [r for r in records if int(r["width"])==width and r["kernel"]=="attendTile"]
            assert int(item["calls"])==10*len(rounds)
            print(v,width,"attention summed and exclusive ms",int(item["kernel_ns"])/1e6,int(item["exclusive_ns"])/1e6)
        assert all(r["kernel"]!="deltaGroup" for r in parts)
        assert sum(int(r["calls"]) for r in parts if r["kernel"]=="bankDelta")==30*len(rounds)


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
