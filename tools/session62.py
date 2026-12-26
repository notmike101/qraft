"""Capture a separate four-turn diagnostic and verify the live draft skips."""
from collections import Counter
from contextlib import closing
import csv
from pathlib import Path
import re
import sqlite3
from statistics import median
import subprocess
import sys

from opening58 import B, WIDTHS, digest, process, read
from replay62 import choices, save, tail_inputs
from session59 import extract_targets, idle, record, verify_trace
from session61 import exclusive_time
from trials62 import BINARY, validate

SOURCE = "agent62-cache-skip62"
BASE = Path("profiles/v62-session")
EXE = Path("build/v4-v62-session.exe")
DRAWS = BASE.with_suffix(".csv")


def options():
    _,meta = process(SOURCE)
    assert meta["sha256"]==BINARY and "--tail-skip" in meta["args"]
    return [*meta["args"][1:],"--audit-draws",str(DRAWS)]


def audit(rows):
    """Condition both schedules on the positions the new process actually visited."""
    pack = choices("agent")
    _,old,_,cap,head,_,_,_ = pack
    starts,normal,active,planned,_ = tail_inputs("agent",pack)
    with Path("results/v62-audit-agent/draws.csv").open() as before,DRAWS.open() as after:
        pairs = list(zip(csv.reader(before),csv.reader(after),strict=True))
    updates,live,skips,drift = [],[],[],[]
    for t,ref in enumerate(rows):
        counts = Counter(dict.fromkeys(("visible","anchors","skips","accepted","rollbacks","changed_mass",
            "changed_features","changed_confidence","changed_match","changed_skip","changed_width"),0))
        last,frontier = -8,0
        deltas,first_delta = [],[]
        for pos in range(ref["visible"]):
            i = starts[t]+pos
            prev,now = pairs[i]
            assert prev[:2]==now[:2]==[str(t),str(pos)] and len(prev)==len(now)==15
            counts["visible"] += 1
            counts["changed_mass"] += int(prev[2]!=now[2])
            counts["changed_features"] += int(prev[14]!=now[14])
            w,keep = map(int,now[12:14])
            if not w:
                assert pos!=frontier or (pos==cap-1 and t==0)
                continue
            assert pos==frontier
            frontier += keep
            switch = counts["anchors"]>=16 and pos*2<counts["anchors"]*5
            want_skip = (switch and pos+8<=cap and 1<=i-last<7 and 0<=old[i,2]<.75 and
                         head[i,2]>.5 and planned[last,i-last]==1)
            width = int(active[i] if switch else normal[i]) if pos+8<=cap else 1
            counts["changed_skip"] += int(want_skip!=(w==-2))
            counts["changed_confidence"] += int(prev[5:12]!=now[5:12])
            counts["changed_match"] += int(prev[3]!=now[3])
            deltas.append(max(abs(float(x)-float(y)) for x,y in zip(prev[5:12],now[5:12],strict=True)))
            first_delta.append(abs(float(prev[5])-float(now[5])))
            if w==-2:
                counts["skips"] += 1
                assert keep==1
                actual = 1
            else:
                assert w in WIDTHS and w==int(now[4]) and keep==min(w,int(now[3])+1)
                if pos+8<=cap:
                    last = i
                actual = w
            expected = 1 if want_skip else width
            counts["changed_width"] += int(actual!=expected)
            if actual!=expected or want_skip!=(w==-2) or prev[3]!=now[3]:
                drift.append(dict(turn=t,pos=pos,forecast_skip=int(want_skip),actual_skip=int(w==-2),
                                  forecast_width=expected,actual_width=actual,
                                  forecast_keep=min(expected,int(prev[3])+1),actual_keep=keep,
                                  old_match=prev[3],new_match=now[3],max_confidence_delta=deltas[-1]))
            counts["anchors"] += 1
            counts["accepted"] += keep-1
            counts["rollbacks"] += int(keep<actual)
            live.append((t,actual))
            skips.append(int(w==-2))
        assert counts["anchors"]==int(ref["rounds"])
        assert frontier==ref["visible"]+int(ref["eos"])-1
        assert all(counts[k]==int(ref[k]) for k in ("skips","rollbacks","accepted"))
        assert counts["changed_mass"]==counts["changed_features"]==0
        updates.append(dict(turn=t,**counts,max_confidence_delta=max(deltas),
                            median_delta=median(deltas),p95_delta=sorted(deltas)[(95*len(deltas)-1)//100],
                            max_first_delta=max(first_delta)))
    assert len(pairs)==4515
    return live,skips,updates,drift


def export():
    rows = validate(SOURCE,True,True)
    live,skips,updates,drift = audit(rows)
    with closing(sqlite3.connect(BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        log = verify_trace(db,SOURCE,BINARY,EXE,BASE,__file__,options())
        assert "tail_skip=1" in log and "zip_down=1" in log
        counts = [int(s) for s in re.findall(r"tail_skips run=\d+ count=(\d+)",log)]
        assert counts==[r["skips"] for r in rows]
        nodes = extract_targets(db,live,expected=sum(int(r["rounds"]) for r in rows))
        for node,skip in zip(nodes,skips,strict=True):
            node["skip"] = skip
        # Each skipped round publishes its accepted feature on the normal draft stream.
        # No publication after the last round is required until the next request.
        offset_calls,offset_ns = db.execute("""SELECT count(*),sum(k.end-k.start)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
            WHERE s.value='setHistoryOffset'""").fetchone()
        publications = sum(skip for j,skip in enumerate(skips)
                           if j+1<len(live) and live[j][0]==live[j+1][0])
        assert publications==offset_calls
        spans,draft_ns = db.execute("SELECT count(*),sum(end-start) FROM NVTX_EVENTS WHERE text='draft'").fetchone()
        assert len(nodes)-sum(skips)-7<=spans<=len(nodes)-sum(skips)
        save("ranges",[dict(offset_calls=offset_calls,offset_ns=offset_ns,draft_calls=spans,draft_ns=draft_ns)])
        save("audit",updates)
        save("drift",drift)
        save("targets",nodes)
        save("verification",exclusive_time(db,nodes))


def check():
    updates = read(B/"v62-audit.csv")
    drift = read(B/"v62-drift.csv")
    nodes = read(B/"v62-targets.csv")
    parts = read(B/"v62-verification.csv")
    spans, = read(B/"v62-ranges.csv")
    runs = [r for r in read(B/"v62-trials.csv") if r["label"]==SOURCE]
    bins = [r for r in read(B/"v62-rounds.csv") if r["label"]==SOURCE]
    assert [int(r["step"]) for r in nodes]==list(range(sum(int(r["rounds"]) for r in runs)))
    assert all(0<int(r["busy_ns"])<=int(r["span_ns"])<=int(r["target_ns"]) for r in nodes)
    assert all(0<=int(r["gate_overlap_ns"])<=int(r["copy_ns"]) for r in nodes)
    assert all(r["skip"]=="0" or (r["skip"]=="1" and r["width"]=="1") for r in nodes)
    assert Counter((r["turn"],r["width"]) for r in nodes)=={
        (r["run"],r["width"]):int(r["rounds"]) for r in bins}
    for t,(audit,ref) in enumerate(zip(updates,runs,strict=True)):
        subset = [r for r in nodes if int(r["turn"])==t]
        assert len(subset)==int(audit["anchors"])==int(ref["rounds"])
        assert sum(int(r["skip"]) for r in subset)==int(ref["skips"])
        assert all(audit[k]==ref[k] for k in ("visible","skips","accepted","rollbacks"))
        assert int(audit["changed_mass"])==int(audit["changed_features"])==0
        assert 0<=float(audit["median_delta"])<=float(audit["p95_delta"])<=float(audit["max_confidence_delta"])<=1
        changes = [r for r in drift if int(r["turn"])==t]
        assert all(0<=int(r["pos"])<int(ref["visible"]) for r in changes)
        for field,x,y in (("width","forecast_width","actual_width"),("skip","forecast_skip","actual_skip"),
                          ("match","old_match","new_match")):
            assert sum(r[x]!=r[y] for r in changes)==int(audit["changed_"+field])
        for r in changes:
            assert int(r["forecast_keep"])==min(int(r["forecast_width"]),1+int(r["old_match"]))
            assert int(r["actual_keep"])==min(int(r["actual_width"]),1+int(r["new_match"]))
    assert sum(int(r["visible"]) for r in updates)==4515
    skips = sum(int(r["skip"]) for r in nodes)
    assert skips-4<=int(spans["offset_calls"])<=skips
    assert len(nodes)-skips-7<=int(spans["draft_calls"])<=len(nodes)-skips
    print("spans",spans)
    for key in ("changed_features","changed_mass","changed_match","changed_confidence","changed_skip","changed_width"):
        print(key,sum(int(r[key]) for r in updates))
    for w in WIDTHS:
        cut = [r for r in nodes if int(r["width"])==w]
        timings = [r for r in parts if int(r["width"])==w]
        assert sum(int(p["calls"]) for p in timings)==sum(int(t["nodes"]) for t in cut)
        assert sum(int(p["exclusive_ns"]) for p in timings)==sum(int(t["busy_ns"]) for t in cut)
        for flag in range(2 if w==1 else 1):
            subset = [r for r in cut if int(r["skip"])==flag]
            print(w,flag,len(subset),"target, gate, down, copies, during gate, fill, input ms",
                  *(round(sum(int(r[k]) for r in subset)/len(subset)/1e6,4) for k in
                    ("target_ns","gate_ns","down_ns","copy_ns","gate_overlap_ns","fill_ns","input_ns")))
    contributions = Counter()
    for row in parts:
        if int(row["width"])<=2:
            contributions[row["kernel"]] += int(row["exclusive_ns"])
    print("width 1 and 2 exclusive seconds",{k:round(v/1e9,4) for k,v in contributions.most_common(12)})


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
