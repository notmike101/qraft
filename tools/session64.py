"""Measure the gate/up kernels on a four-turn Nsight Systems replay, outside qualification."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from opening58 import B, WIDTHS, digest, process, read, sweeps
from route64 import save
from session59 import extract_targets, idle, record, verify_trace
from session61 import exclusive_time
from session63 import audit
from trials64 import BINARY, validate

SOURCE = "agent64-cache-paired64"
BASE = Path("profiles/v64-session")
PRIOR = Path("profiles/v63-session")
EXE = Path("build/v4-v64-session.exe")
DRAWS = BASE.with_suffix(".csv")


def options():
    _,meta = process(SOURCE)
    assert meta["sha256"]==BINARY and "--pair-routes" in meta["args"]
    return [*meta["args"][1:],"--audit-draws",str(DRAWS)]


def products(db,version):
    ranges = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start")
    for sweep,(start,end) in enumerate(ranges):
        query = """SELECT s.value,d.value,k.gridX,k.gridY,k.blockX,count(*),sum(k.end-k.start)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds d ON d.id=k.demangledName
            JOIN StringIds s ON s.id=k.shortName WHERE k.start>=? AND k.end<=?
            AND s.value IN ('stageGate','routedTile','matrixExpert','activateDown')
            GROUP BY 1,2,3,4,5 ORDER BY 1,2,3,4,5"""
        for kernel,name,x,y,threads,calls,ns in db.execute(query,(start,end)):
            if kernel=="stageGate":
                assert version==64 and x==8 and threads==256
                role,bits,width,rows = "stage",{704:4,960:5}[y],0,0
            elif kernel=="activateDown":
                assert (x,y,threads)==(2,960,256)
                role,bits,width,rows = "activate",0,0,0
            else:
                assert threads==128
                args = [int(v) for v in re.findall(r"\(int\)(\d+)",name.split(">")[0])]
                bits = args[0]-8
                rows = args[1]
                role = "down" if x>=64 else "gate_up"
                width = {256:4,352:8}[y]
                if kernel=="routedTile" and version==64:
                    width = args[3]
                    assert width in (4,8,16) and role=="gate_up"
                assert x*4*rows==(2048 if role=="down" else 512)
            yield dict(version=version,sweep=sweep,role=role,bits=bits,kernel=kernel,width=width,
                       rows_per_warp=rows,x=x,y=y,calls=calls,elapsed_ns=ns)


def export():
    rows = validate(SOURCE,True,True)
    live,checks = audit(rows,PRIOR.with_suffix(".csv"),DRAWS)
    save("audit",checks)
    def connect(path):
        return closing(sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True))
    with connect(BASE) as db:
        log = verify_trace(db,SOURCE,BINARY,EXE,BASE,__file__,options())
        assert "pair_routes=1" in log and "audit_prefill" not in log
        spans,shapes = sweeps(db,log)
        save("sweeps",spans)
        save("shapes",shapes)
        selected = list(products(db,64))
        nodes = extract_targets(db,live,expected=2429)
        save("targets",nodes)
        save("verification",exclusive_time(db,nodes))
    with connect(PRIOR) as db:
        save("experts",list(products(db,63))+selected)


def check():
    audit_rows = read(B/"v64-audit.csv")
    assert len(audit_rows)==4 and sum(int(r["visible"]) for r in audit_rows)==4515
    assert all(r[k]=="0" for r in audit_rows for k in ("mass","feature","confidence","match","schedule"))
    spans = read(B/"v64-sweeps.csv")
    shapes = read(B/"v64-shapes.csv")
    chunks = [269,248,171,63]
    assert [int(r["chunks"]) for r in spans]==chunks
    for s in spans:
        group = [r for r in shapes if r["start_token"]==s["start_token"]]
        assert sum(int(r["calls"]) for r in group)==int(s["calls"])
        assert sum(int(r["elapsed_ns"]) for r in group)==int(s["summed_ns"])
        assert int(s["h2d_ns"])==int(s["h2d_outside_ns"])+int(s["h2d_overlap_ns"])
        assert int(s["span_ns"])==sum(int(s[k]) for k in ("busy_ns","h2d_outside_ns","other_copy_only_ns","neither_ns"))
    data = read(B/"v64-experts.csv")
    for v in (63,64):
        totals = Counter()
        for sweep,blocks in enumerate(chunks):
            launched = Counter()
            for r in data:
                if int(r["version"])==v and int(r["sweep"])==sweep:
                    bits,width = int(r["bits"]),int(r["width"])
                    launched[r["role"],bits,width] += int(r["calls"])
                    totals[r["role"],bits] += int(r["elapsed_ns"])
            expected = {("activate",0,0):40}
            for bits,count in ((4,24),(5,16)):
                if v==64:
                    expected["stage",bits,0] = count
                for width in ((4,8,16) if v==64 else (4,8)):
                    expected["gate_up",bits,width] = count*2
            for bits,count in ((5,16),(6,24)):
                for width in (4,8):
                    expected["down",bits,width] = count
            assert launched=={k:n*blocks for k,n in expected.items()},launched
        print(v,"summed kernel seconds",{k:round(n/1e9,4) for k,n in totals.items()})
        print(v,"gate and up including staging",round(sum(totals[k] for k in totals if k[0] in ("stage","gate_up"))/1e9,4))
    print("sweeps s",{k:round(sum(int(r[k]) for r in spans)/1e9,5)
                      for k in ("span_ns","busy_ns","h2d_ns","h2d_outside_ns","neither_ns","host_gather_ns")})
    targets = read(B/"v64-targets.csv")
    kernels = read(B/"v64-verification.csv")
    assert len(targets)==2429
    for a,b in zip(targets,read(B/"v63-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))
    for width in WIDTHS:
        parts = [r for r in kernels if int(r["width"])==width]
        rounds = [r for r in targets if int(r["width"])==width]
        assert sum(int(r["calls"]) for r in parts)==sum(int(r["nodes"]) for r in rounds)
        assert sum(int(r["exclusive_ns"]) for r in parts)==sum(int(r["busy_ns"]) for r in rounds)
        assert not {r["kernel"] for r in parts}.intersection(("stageGate","routedTile","matrixExpert"))
        print(width,len(rounds),"mean target ms",round(sum(int(r["target_ns"]) for r in rounds)/len(rounds)/1e6,4))
    total = Counter()
    for r in kernels:
        total[r["kernel"]] += int(r["exclusive_ns"])
    print("verification exclusive s",{k:round(n/1e9,4) for k,n in total.most_common(10)})


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        idle()
        validate(SOURCE,True,True)
        assert not DRAWS.exists()
        record(SOURCE,BINARY,EXE,BASE,__file__,options())
    elif sys.argv[1:]==["export"]:
        export()
        check()
    else:
        assert len(sys.argv)==1
        check()
