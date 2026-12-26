"""Separate the routed projections, copy overlap and agent verification in Nsight Systems."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from down61 import save
from opening58 import B, digest, process, read, sweeps
from session59 import extract_targets, idle, record, verify_trace
from trials61 import BINARY, validate

SOURCE = "agent61-cache-down61"
BASE = Path("profiles/v61-session")
EXE = Path("build/v4-v61-session.exe")


def options():
    _, meta = process(SOURCE)
    assert meta["sha256"]==BINARY and "--zip-down" in meta["args"]
    return meta["args"][1:]


def projections(db, version):
    rows = []
    ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start"))
    for sweep,(start,end) in enumerate(ranges):
        sql = """SELECT d.value,k.gridX,k.gridY,count(*),sum(k.end-k.start)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds d ON k.demangledName=d.id
            WHERE k.start>=? AND k.end<=? AND k.shortName IN
            (SELECT id FROM StringIds WHERE value IN ('matrixExpert','activateDown','swiglu','routedTile'))
            GROUP BY 1,2,3 ORDER BY 1,2,3"""
        for name,x,y,count,ns in db.execute(sql,(start,end)):
            if "swiglu" in name or "activateDown" in name:
                if x==512:  # The shared expert has its own SiLU launch.
                    continue
                assert (x,y)==((4096,1) if version==60 else (2,960))
                role,bits,width,n = "activation",0,0,0
            else:
                values = [int(v) for v in re.findall(r"\(int\)(\d+)",name)]
                bits = {12:4,13:5,14:6}[values[0]]
                n = values[1]
                width = {256:4,352:8}[y]
                role = "down" if x>=64 else "gate_up"
                assert x*n*4 == (2048 if role=="down" else 512)
                if role=="down":
                    assert (512 in values) and bits in (5,6)
                    assert n == (8 if width==4 or (version==61 and bits==5) else 4)
                    if version==61:
                        assert "(bool)1>" in name
            rows.append(dict(version=version,sweep=sweep,role=role,bits=bits,width=width,
                             rows_per_warp=n,calls=count,elapsed_ns=ns))
    return rows


def exclusive_time(db,targets):
    """Attribute only intervals with exactly one running kernel to its name.

    Overlap is charged once to a separate row. The resulting sum must equal
    the interval union in each round, regardless of how many streams overlap.
    """
    ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='target verify' ORDER BY start"))
    assert len(ranges)==len(targets)
    graphs = tuple(r[0] for r in db.execute("""SELECT DISTINCT graphId FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE shortName IN (SELECT id FROM StringIds WHERE value='candidates') AND start>=?""",(ranges[0][0],)))
    assert len(graphs)==6
    query = """SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName WHERE k.start>=? AND k.graphId IN (?,?,?,?,?,?)
        ORDER BY k.start"""
    stream = iter(db.execute(query,(ranges[0][0],*graphs)))
    item = next(stream,None)
    cells = {}
    for (begin,end),step in zip(ranges,targets,strict=True):
        width = step["width"]
        points = []
        while item and item[0]<end:
            a,b,name = item
            if a>=begin:
                assert a<=b<=end
                points.extend(((a,1,name),(b,-1,name)))
                cells.setdefault((width,name),Counter()).update(calls=1,kernel_ns=b-a)
            item = next(stream,None)
        assert len(points)==2*step["nodes"]
        active = Counter()
        prev, busy, count = begin,0,0
        for now,kind,name in sorted(points):
            if now>prev and count:
                key = next(iter(active)) if count==1 else "overlap"
                cells.setdefault((width,key),Counter())["exclusive_ns"] += now-prev
                busy += now-prev
            prev = now
            count += kind
            active[name] += kind
            if not active[name]:
                del active[name]
        assert count==0 and not active and busy==step["busy_ns"]
    return [dict(width=w,kernel=name,calls=c["calls"],kernel_ns=c["kernel_ns"],exclusive_ns=c["exclusive_ns"])
            for (w,name),c in sorted(cells.items())]


def export():
    def connect(base):
        return closing(sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True))
    with connect(BASE) as db:
        log = verify_trace(db,SOURCE,BINARY,EXE,BASE,__file__,options())
        assert "zip_down=1" in log and "zip_q8=1" in log
        summary, shapes = sweeps(db,log)
        save("sweeps",summary)
        save("shapes",shapes)
        selected = projections(db,61)
        # The v59, v60 and v61 sessions take the same verification widths.
        # Verify every observed launch before using that ordering for aggregation.
        live = [(int(r["turn"]),int(r["width"])) for r in read(B/"v59-targets.csv")]
        nodes = extract_targets(db,live)
        save("targets",nodes)
        save("verification",exclusive_time(db,nodes))
    with connect(Path("profiles/v60-session")) as db:
        save("experts",projections(db,60)+selected)


def check():
    spans = read(B/"v61-sweeps.csv")
    shapes = read(B/"v61-shapes.csv")
    blocks = [269,248,171,63]
    assert [int(r["chunks"]) for r in spans]==blocks
    for r,b in zip(spans,blocks,strict=True):
        parts = [s for s in shapes if s["start_token"]==r["start_token"]]
        d = {k:int(v) for k,v in r.items()}
        assert sum(int(s["calls"]) for s in parts)==d["calls"]
        assert sum(int(s["elapsed_ns"]) for s in parts)==d["summed_ns"]
        assert d["h2d_ns"]==d["h2d_outside_ns"]+d["h2d_overlap_ns"]
        assert d["span_ns"]==sum(d[k] for k in ("busy_ns","h2d_outside_ns","other_copy_only_ns","neither_ns"))
        assert sum(int(s["calls"]) for s in parts if s["kernel"]=="activateDown")==40*b
    print("Sweep span, H2D outside and gap in seconds",
          *[round(sum(int(r[k]) for r in spans)/1e9,4) for k in ("span_ns","h2d_outside_ns","neither_ns")])
    table = read(B/"v61-experts.csv")
    for version in (60,61):
        total = Counter()
        for i,b in enumerate(blocks):
            counts = Counter()
            for r in table:
                if int(r["version"])==version and int(r["sweep"])==i:
                    counts[r["role"],int(r["bits"]),int(r["width"])] += int(r["calls"])
                    total[r["role"],int(r["bits"])] += int(r["elapsed_ns"])
            assert counts.pop(("activation",0,0))==40*b
            for width in (4,8):
                for role,bits,num in [("down",5,16),("down",6,24),("gate_up",4,48),("gate_up",5,32)]:
                    assert counts.pop((role,bits,width)) == num*b
            assert not counts
        print(version,"summed kernel seconds",{k:round(v/1e9,4) for k,v in total.items()})
    nodes = read(B/"v61-targets.csv")
    assert len(nodes)==2358
    for a,b in zip(nodes,read(B/"v59-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("step","turn","width"))
        assert 0<int(a["busy_ns"])<=int(a["span_ns"])<=int(a["target_ns"])
    for w in (1,2,3,4,6,8):
        group = [r for r in nodes if int(r["width"])==w]
        print(w,len(group),"mean target, input, gate, down and copy ms",
              *[round(sum(int(r[k]) for r in group)/len(group)/1e6,4)
                for k in ("target_ns","input_ns","gate_ns","down_ns","copy_ns")])

    by_kernel = read(B/"v61-verification.csv")
    for w in (1,2,3,4,6,8):
        parts = [r for r in by_kernel if int(r["width"])==w]
        targets = [r for r in nodes if int(r["width"])==w]
        assert sum(int(p["calls"]) for p in parts)==sum(int(t["nodes"]) for t in targets)
        assert sum(int(p["exclusive_ns"]) for p in parts)==sum(int(t["busy_ns"]) for t in targets)
        assert all(p["kernel"]=="overlap" or 0<=int(p["exclusive_ns"])<=int(p["kernel_ns"]) for p in parts)
    for widths in ((1,2),(1,2,3,4,6,8)):
        contributions = Counter()
        for r in by_kernel:
            if int(r["width"]) in widths:
                contributions[r["kernel"]] += int(r["exclusive_ns"])
        print(widths,"seconds by kernel, charging overlap once",
              {k:round(v/1e9,4) for k,v in contributions.most_common(10)})

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        idle()
        validate(SOURCE,True,True)
        record(SOURCE,BINARY,EXE,BASE,__file__,options())
    elif sys.argv[1:]==["export"]:
        export()
        check()
    else:
        assert len(sys.argv)==1
        check()
