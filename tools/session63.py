"""Profile the grouped prompt and single-position agent kernels outside timed trials."""
from collections import Counter
from contextlib import closing
import csv
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from opening58 import B, WIDTHS, digest, process, read, sweeps
from session59 import extract_targets, idle, record, verify_trace
from session61 import exclusive_time
from trials63 import BINARY, save, validate

SOURCE = "agent63-cache-q8tiles63"
BASE = Path("profiles/v63-session")
EXE = Path("build/v4-v63-session.exe")
DRAWS = BASE.with_suffix(".csv")


def options():
    _,meta = process(SOURCE)
    assert meta["sha256"]==BINARY
    assert all(flag in meta["args"] for flag in ("--tail-skip","--narrow-q8","--residual-q8"))
    return [*meta["args"][1:],"--audit-draws",str(DRAWS)]


def products(db, version):
    # Two different products can have identical launch geometry. Use the
    # compile-time reduction length to distinguish them in the trace.
    ranges = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start")
    for sweep,(start,end) in enumerate(ranges):
        rows = db.execute("""SELECT s.value,d.value,k.gridX,k.gridY,k.gridZ,count(*),sum(k.end-k.start)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds d ON d.id=k.demangledName
            JOIN StringIds s ON s.id=k.shortName
            WHERE k.start>=? AND k.end<=? AND s.value IN ('zipPositions','zippedPrompt','staticPrompt')
            GROUP BY 1,2,3,4,5 ORDER BY 1,2,3,4,5""",(start,end))
        for kernel,full,x,y,z,calls,ns in rows:
            values = [int(v) for v in re.findall(r"\(int\)(\d+)",full.split(">")[0])]
            n = values[{"zipPositions":1,"zippedPrompt":0,"staticPrompt":-2}[kernel]]
            if kernel=="zipPositions":
                role = "stage"
            elif n!=2048:
                role = {8192:"res-down",256:"res-up",512:"shared-down",4096:"out"}[n]
            elif kernel=="staticPrompt":
                # v62 combines 80 shared and 20 K/V products per block of 256 tokens.
                role = "small" if version==62 else "kv"
            else:
                role = {192:"gdn",128:"qsa",4:"shared-up"}[z]
            yield dict(version=version,sweep=sweep,kernel=kernel,role=role,n=n,x=x,y=y,z=z,calls=calls,elapsed_ns=ns)


def audit(rows, prior=Path("profiles/v62-session.csv"), current=DRAWS):
    with prior.open() as before,current.open() as after:
        pairs = iter(zip(csv.reader(before),csv.reader(after),strict=True))
        live,checks = [],[]
        for turn,row in enumerate(rows):
            deltas = Counter(dict.fromkeys(("mass","feature","confidence","match","schedule"),0))
            for pos in range(row["visible"]):
                old,new = next(pairs)
                assert old[:2]==new[:2]==[str(turn),str(pos)] and len(old)==len(new)==15
                deltas.update(mass=int(old[2]!=new[2]),feature=int(old[14]!=new[14]),
                              confidence=int(old[5:12]!=new[5:12]),match=int(old[3:5]!=new[3:5]),
                              schedule=int(old[12:14]!=new[12:14]))
                width = int(new[12])
                if width:
                    assert width in WIDTHS or (width==-2 and new[13]=="1")
                    live.append((turn,1 if width==-2 else width))
            checks.append(dict(turn=turn,visible=row["visible"],**deltas))
        assert next(pairs,None) is None
    return live,checks


def export():
    rows = validate(SOURCE,True,True)
    live,checks = audit(rows)
    save("audit",checks)
    def connect(path):
        return closing(sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True))
    with connect(BASE) as db:
        log = verify_trace(db,SOURCE,BINARY,EXE,BASE,__file__,options())
        assert "narrow_q8=1" in log and "residual_q8=1" in log
        summary,shapes = sweeps(db,log)
        save("sweeps",summary)
        save("shapes",shapes)
        selected = list(products(db,63))
        nodes = extract_targets(db,live,expected=2429)
        save("targets",nodes)
        save("verification",exclusive_time(db,nodes))
    with connect(Path("profiles/v62-session")) as db:
        save("products",list(products(db,62))+selected)


def check():
    spans = read(B/"v63-sweeps.csv")
    shapes = read(B/"v63-shapes.csv")
    blocks = [269,248,171,63]
    assert [int(r["chunks"]) for r in spans]==blocks
    for r in spans:
        parts = [s for s in shapes if s["start_token"]==r["start_token"]]
        d = {k:int(v) for k,v in r.items()}
        assert sum(int(s["calls"]) for s in parts)==d["calls"]
        assert sum(int(s["elapsed_ns"]) for s in parts)==d["summed_ns"]
        assert d["h2d_ns"]==d["h2d_outside_ns"]+d["h2d_overlap_ns"]
        assert d["span_ns"]==sum(d[k] for k in ("busy_ns","h2d_outside_ns","other_copy_only_ns","neither_ns"))
    print("seconds", {k:round(sum(int(r[k]) for r in spans)/1e9,4)
                      for k in ("span_ns","busy_ns","h2d_ns","h2d_outside_ns","neither_ns","host_gather_ns")})
    data = read(B/"v63-products.csv")
    for v in (62,63):
        total = Counter()
        for sweep,b in enumerate(blocks):
            count = Counter()
            for r in data:
                if int(r["version"])==v and int(r["sweep"])==sweep:
                    count[r["role"]] += int(r["calls"])
                    total[r["role"]] += int(r["elapsed_ns"])
            expected = dict(gdn=30,qsa=10,out=40,**{"res-down":80,"res-up":80,"shared-down":40})
            expected.update({"small":100,"stage":80} if v==62 else {"kv":20,"shared-up":80,"stage":320})
            assert count=={k:n*b for k,n in expected.items()},count
        print(v,"seconds", {k:round(n/1e9,4) for k,n in total.items()},"all",round(sum(total.values())/1e9,4))

    checks = read(B/"v63-audit.csv")
    assert len(checks)==4 and sum(int(c["visible"]) for c in checks)==4515
    assert all(c[key]=="0" for c in checks for key in ("mass","feature","confidence","match","schedule"))
    nodes = read(B/"v63-targets.csv")
    assert len(nodes)==2429
    for a,b in zip(nodes,read(B/"v62-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))
    kernels = read(B/"v63-verification.csv")
    for w in WIDTHS:
        group = [r for r in nodes if int(r["width"])==w]
        parts = {r["kernel"]:r for r in kernels if int(r["width"])==w}
        assert sum(int(p["calls"]) for p in parts.values())==sum(int(t["nodes"]) for t in group)
        assert sum(int(p["exclusive_ns"]) for p in parts.values())==sum(int(t["busy_ns"]) for t in group)
        inputs = {"narrowInput":30,"subwarpInput":10} if w==1 else {"jointPanel":40}
        assert all(int(parts[k]["calls"])==n*len(group) for k,n in inputs.items())
        assert sum(int(parts[k]["kernel_ns"]) for k in inputs)==sum(int(t["input_ns"]) for t in group)
        print(w,len(group),"mean target, input, gate, down and copy ms",
              *[round(sum(int(r[k]) for r in group)/len(group)/1e6,4)
                for k in ("target_ns","input_ns","gate_ns","down_ns","copy_ns")])

    budget()


def budget():
    """Use timestamps for the streaming budget. Trace coverage is diagnostic only."""
    rows = [r for r in read(B/"v63-trials.csv") if r["case"]=="agent" and r["narrow_q8"]=="1"]
    starts = len({r["pid"] for r in rows})
    assert starts==2 and len(rows)==4*starts
    stream = sum(float(r["last_ms"])-float(r["ttft_ms"]) for r in rows)/1000/starts
    intervals = sum(int(r["visible"])-1 for r in rows)/starts
    rounds = sum(int(r["rounds"]) for r in rows)/starts
    verify = sum(float(r["verify_ms"]) for r in rows)/1000/starts
    assert intervals==4511 and rounds==2429 and stream>verify
    # Hold measured non-verification time fixed. This is a planning scenario,
    # not a prediction for schedules that change the number of launches.
    for goal in (225,250,275,300,316.322):
        allowance = intervals/goal-(stream-verify)
        print(goal,"save s, verify ms/round, percent shorter verification",
              round(stream-intervals/goal,4), round(allowance*1000/rounds,4),
              round(100*(1-allowance/verify),3))
    for version in (62,63):
        kernels = read(B/f"v{version}-verification.csv")
        cost = Counter()
        for r in kernels:
            cost[r["kernel"]] += int(r["exclusive_ns"])
        inputs = ("narrowInput","subwarpInput") if version==63 else ("gdnInput","qkvProjection")
        print(version,"single-position input, exclusive s",round(sum(cost[k] for k in inputs)/1e9,5))
        print(version,"exclusive seconds",{k:round(n/1e9,4) for k,n in cost.most_common(10)})
    spans = read(B/"v63-sweeps.csv")
    shapes = read(B/"v63-shapes.csv")
    # The critical path can be shorter than the sum when streams overlap.
    cost = Counter()
    for r in shapes:
        cost[r["kernel"]] += int(r["elapsed_ns"])
    print("prefill, summed kernel seconds",{k:round(n/1e9,4) for k,n in cost.most_common(10)})
    h2d = sum(int(s["h2d_ns"]) for s in spans)
    exposed = sum(int(s["h2d_outside_ns"]) for s in spans)
    print("sweeps H2D, GB, exposed s, percent overlapped",
          sum(int(s["h2d_bytes"]) for s in spans)/1e9,round(exposed/1e9,4),round(100*(1-exposed/h2d),2))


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
