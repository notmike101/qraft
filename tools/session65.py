"""Profile and audit 512-position expert groups on the frozen four-turn opening."""
from collections import Counter
from contextlib import closing
import csv
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from opening58 import B, WIDTHS, digest, process, read, sweeps
from session59 import extract_targets, idle, record, verify_trace
from session61 import exclusive_time
from session63 import audit
from trials64 import validate

SOURCE = "agent64-cache-paired64"
BASE = Path("profiles/v65-session")
EXE = Path("build/v4-v65-session.exe")
NATIVE = Path("build/window65/spec150.exe")
BINARY = "629f474e2637e97ea29ed1f9ffe18aaf10c824007ea2db207cf40b0048154881"
DRAWS = BASE.with_suffix(".csv")
ROUTES = BASE.with_suffix(".bin")


def save(name, rows):
    with (B/f"v65-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--pair-routes")+1,"--route-window")
    return [*args,"--audit-draws",str(DRAWS),"--audit-prefill",str(ROUTES)]


def capture():
    idle()
    validate(SOURCE,True,True)
    record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE)


def operation(r):
    kernel,x = r["kernel"],int(r["grid_x"])
    if kernel=="stageGate":
        return "stage"
    if kernel=="activateDown":
        return "activate"
    if kernel in ("routedTile","matrixExpert"):
        return "down" if x>=64 else "gate_up"
    if kernel in ("scheduleTails","distribute","route","census","weighted"):
        return "lists_and_reduce"
    if kernel=="zippedPrompt":
        return "grouped_Q8"
    if kernel in ("attendTile","delta"):
        return kernel
    if kernel=="logPromptRoutes":
        return "diagnostic"
    return "other"


def proof():
    records = []
    for name in ("down","window-64"):
        base = Path(f"results/v65-{name}")
        identity = json.loads(base.with_suffix(".hash").read_bytes())
        path = Path(identity["Path"])
        sha = digest(path.read_bytes())
        assert sha==identity["Hash"].lower()
        assert not base.with_suffix(".err").read_bytes()
        rows = read(base.with_suffix(".csv"))
        if name=="down":
            assert len(rows)==18
            save("down",rows)
            floats = sum(int(r["exact"]) for r in rows)
        else:
            assert len(rows)==960 and all(int(r["exact"])==4194304 and r["seed"]=="64" for r in rows)
            assert all(int(r["arm"]) in (0,1) and float(r["us"])>0 for r in rows)
            save("gate",rows)
            floats = sum(int(r["exact"]) for r in rows if r["pass"]=="0")
        records.append(dict(test=name,sha256=sha,observations=len(rows),compared_floats=floats))
    prior = Path("results/v64-route.bin").read_bytes()
    observed = ROUTES.read_bytes()
    assert len(prior)==192574*40*8 and observed==prior
    records.append(dict(test="ranked_routes",sha256=digest(observed),observations=len(prior),compared_floats=0))
    records.append(dict(test="session",sha256=BINARY,observations=4515,compared_floats=0))
    save("checks",records)


def export():
    rows = validate(SOURCE,True,True)
    live,checks = audit(rows,Path("profiles/v64-session.csv"),DRAWS)
    assert DRAWS.read_bytes()==Path("profiles/v64-session.csv").read_bytes()
    save("audit",checks)
    proof()
    uri = BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        log = verify_trace(db,SOURCE,BINARY,EXE,BASE,__file__,options())
        assert "route_window=1" in log and "audit_prefill tokens=192574 bytes=61623680" in log
        stops = [dict(re.findall(r"(\w+)=(\S+)",line)) for line in log.splitlines() if line.startswith("run=")]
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
    tested = read(B/"v65-checks.csv")
    assert tested[-1]["sha256"]==BINARY and int(tested[-2]["observations"])==192574*40*8
    for arm in tested:
        assert re.fullmatch("[0-9a-f]{64}",arm["sha256"])
    downs = read(B/"v65-down.csv")
    assert len(downs)==18 and int(tested[0]["compared_floats"])==18*8388608
    for j,r in enumerate(downs):
        assert (int(r["layer"]),int(r["bits"]))==((0,5) if j<9 else (25,6))
        assert int(r["start"])==(0,68864,132352,176128,191744,-1,-2,-3,-4)[j%9]
        assert int(r["exact"])==8388608
        regular,tail = int(r["regular"]),int(r["tails"])
        assert regular<=608 and tail<=256 and regular+tail<=736
        if j%9>=5:
            assert (regular,tail)==[(512,0),(512,0),(480,256),(608,0)][j%9-5]
    gate = read(B/"v65-gate.csv")
    assert len(gate)==960 and int(tested[1]["compared_floats"])==80*4194304
    fields = "seed layer bits start pass arm exact".split()
    for old,r in zip(read(B/"v64-window.csv")[:960],gate,strict=True):
        assert all(r[k]==old[k] for k in fields) and float(r["us"])>0
    audit_rows = read(B/"v65-audit.csv")
    assert audit_rows==read(B/"v64-audit.csv")
    for version in (64,65):
        spans = read(B/f"v{version}-sweeps.csv")
        shapes = read(B/f"v{version}-shapes.csv")
        assert [int(r["chunks"]) for r in spans]==[269,248,171,63]
        totals = Counter()
        for phase in spans:
            group = [r for r in shapes if r["start_token"]==phase["start_token"]]
            assert sum(int(r["calls"]) for r in group)==int(phase["calls"])
            assert sum(int(r["elapsed_ns"]) for r in group)==int(phase["summed_ns"])
            assert int(phase["h2d_ns"])==int(phase["h2d_outside_ns"])+int(phase["h2d_overlap_ns"])
            assert int(phase["span_ns"])==sum(int(phase[k]) for k in
                ("busy_ns","h2d_outside_ns","other_copy_only_ns","neither_ns"))
            n = int(phase["chunks"])
            pairs = n//2 if version==65 else 0
            small = n-2*pairs
            grids = Counter()
            for r in group:
                totals[operation(r)] += int(r["elapsed_ns"])
                if r["kernel"] in ("stageGate","activateDown"):
                    grids[r["kernel"],int(r["grid_y"])] += int(r["calls"])
            assert grids==Counter({("stageGate",704):2*n+22*small,("stageGate",960):16*small,
                                   ("stageGate",1216):38*pairs,("stageGate",256):16*pairs,
                                   ("activateDown",960):2*n+38*small,("activateDown",1472):38*pairs}),grids
            print(version,phase["start_token"],"gate up + stage / down + activation s",[
                round(sum(int(r["elapsed_ns"]) for r in group if operation(r) in which)/1e9,4)
                for which in (("gate_up","stage"),("down","activate"))])
        print(version,"summed s",{k:round(n/1e9,5) for k,n in totals.items()})
        print(version,"sweeps s",{k:round(sum(int(r[k]) for r in spans)/1e9,5)
                 for k in ("span_ns","busy_ns","h2d_ns","h2d_outside_ns","neither_ns","host_gather_ns")})
    targets = read(B/"v65-targets.csv")
    kernels = read(B/"v65-verification.csv")
    assert len(targets)==2429
    for a,b in zip(targets,read(B/"v64-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))
    for width in WIDTHS:
        parts = [r for r in kernels if int(r["width"])==width]
        rounds = [r for r in targets if int(r["width"])==width]
        assert sum(int(r["calls"]) for r in parts)==sum(int(r["nodes"]) for r in rounds)
        assert sum(int(r["exclusive_ns"]) for r in parts)==sum(int(r["busy_ns"]) for r in rounds)
        assert not {r["kernel"] for r in parts}.intersection(("stageGate","routedTile","matrixExpert"))
    print("matched routes, draws, verification shapes and CPU summaries")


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
