"""Audit a four-chunk expert sweep and the full four-turn verifier trace."""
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
from session68 import DRAWS as PRIOR, ROUTES as PRIOR_ROUTES
from trials68 import PAIRS
from trials62 import validate
from sweep69 import plan

SOURCE = "agent68-cache-overlap68"
BASE = Path("profiles/v69-session")
EXE = Path("build/v4-v69-session.exe")
NATIVE = Path("build/route69/spec150.exe")
BINARY = "f372be1da46dd5ad3a843e51100fe3979deb1bf45b327091fd86a6dc64d4c00d"
DRAWS = BASE.with_suffix(".csv")
ROUTES = BASE.with_suffix(".bin")


def save(name, rows):
    with (B/f"v69-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--host-overlap")+1,"--four-chunks")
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
        assert "four_chunks=1" in log and "host_overlap=1" in log and "audit_prefill tokens=192574 bytes=61623680" in log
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


def check(version=69, previous=68, binary=BINARY, fused=False, schedule=plan, batch=1024, compact_down=False, quad_gate=False, fold_q6=False, triple_gate=False):
    identity = {r["item"]:r for r in read(B/f"v{version}-checks.csv")}
    assert identity["engine"]["sha256"]==binary
    for r in read(B/f"v{previous}-checks.csv"):
        if r["item"]!="engine":
            assert identity[r["item"]]==r
    assert read(B/f"v{version}-audit.csv")==read(B/f"v{previous}-audit.csv")
    data = read(B/f"v{version}-sweeps.csv")
    expected = schedule(True)
    stops = expected.ends[:-2]
    assert len(data)==len(stops)
    for row,begin,end in zip(data,[0]+stops[:-1],stops,strict=True):
        assert int(row["start_token"])==begin and int(row["chunks"])*256==end-begin
        assert 0<int(row["busy_ns"])<=int(row["span_ns"])
        assert int(row["h2d_overlap_ns"])+int(row["h2d_outside_ns"])==int(row["h2d_ns"])
    for v in (previous,version):
        spans = read(B/f"v{v}-sweeps.csv")
        shape = read(B/f"v{v}-shapes.csv")
        costs, calls = Counter(),Counter()
        for r in shape:
            costs[r["kernel"]]+=int(r["elapsed_ns"])
            kernel = r["kernel"]
            # The v137 selector shares its short name with the old route
            # compactor. Its 256 one-query blocks have a different grid.
            if v in (137,143,148) and kernel=="compact" and (r["grid_x"],r["block_x"])==("256","512"):
                kernel = "short_list::compact"
            if fold_q6 and v==version:
                kernel = {"storeGrid":"gateGrid","foldedPair":"project"}.get(kernel,kernel)
            calls[kernel,int(r["grid_y"])]+=int(r["calls"])
        if v==version:
            if fused:
                # The quad path splits the regular pairs into two grids.
                if quad_gate:
                    assert compact_down and batch in (1536,2048,2560)
                    assert calls["group",1]==expected.windows
                    if batch==2560:
                        assert not triple_gate and not fold_q6
                        assert calls["gateGrid",664]==calls["project",1328]==67*38
                        assert calls["gateGrid",536]==calls["project",1072]==10*38
                        assert not calls["gateGrid",408] and not calls["project",816]
                    elif batch==2048:
                        assert not triple_gate and not fold_q6
                        assert calls["gateGrid",408]==calls["project",816]==38
                        assert calls["gateGrid",536]==calls["project",1072]==expected.windows-38
                    else:
                        assert calls["gateGrid",408]==expected.windows
                    if triple_gate:
                        assert not fold_q6 and not calls["gateGrid",256]
                        assert calls["residual",256]==3*expected.windows
                    else:
                        assert calls["gateGrid",256]==expected.windows
                    assert not calls["compact",1] and not calls["panelProjection",816]
                else:
                    assert calls["compact",1]==calls["panelProjection",(batch+96)//2]==expected.windows
                assert calls["panelProjection",256]==(1 if triple_gate else 2)*expected.windows
                assert not calls["routedTile",batch+96] and not calls["activateDown",2*(batch+96)+256]
            else:
                assert calls["routedTile",1120]==4*expected.windows
            if compact_down:
                assert fused and batch in (1536,2048,2560) and not calls["matrixExpert",batch+96]
                assert calls["project",256]==expected.windows
                if batch==1536:
                    assert calls["project",816]==expected.windows
            else:
                assert calls["matrixExpert",batch+96]==expected.windows
            assert not calls["routedTile",608]
        print(v,"sweeps s, kernel union s, H2D GB, outside s, D2D GB",
              [round(sum(int(r[k]) for r in spans)/1e9,4) for k in
               ("span_ns","busy_ns","h2d_bytes","h2d_outside_ns","d2d_bytes")])
        print(v,"summed s",[(key,round(costs[key]/1e9,4)) for key in
              ("compact","panelProjection","routedTile","matrixExpert","stageGate","activateDown","zippedPrompt","deltaGroup","attendTile")])
    targets = read(B/f"v{version}-targets.csv")
    assert len(targets)==2429
    for a,b in zip(targets,read(B/f"v{previous}-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))
    kernels = read(B/f"v{version}-verification.csv")
    for width in WIDTHS:
        parts = [r for r in kernels if int(r["width"])==width]
        rounds = [r for r in targets if int(r["width"])==width]
        assert sum(int(r["calls"]) for r in parts)==sum(int(r["nodes"]) for r in rounds)
        assert sum(int(r["exclusive_ns"]) for r in parts)==sum(int(r["busy_ns"]) for r in rounds)
        assert sum(int(r["calls"]) for r in parts if r["kernel"]=="bankDelta")==30*len(rounds)
        assert sum(int(r["calls"]) for r in parts if r["kernel"]=="attendTile")==10*len(rounds)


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
