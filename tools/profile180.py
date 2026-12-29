"""Partition every live verification round in the two fixed traces and the review."""
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
from statistics import median
import sys

import capture180
from opening58 import B, WIDTHS, read
from tiles94 import save

CASES = ("control","parity","review")
LABELS = (*capture180.LABELS,"agent179-cache-parity179")
FIELDS = ("wall_ns","busy_ns","copy_only_ns","copy_during_ns","other_only_ns","other_during_ns","idle_ns","lead_ns","tail_ns",
          "sync_ns","sync_idle_ns","launch_ns","h2d_bytes","d2h_bytes","d2d_bytes",
          "publish_ns","rollback_ns","prior_overlap_ns")


def records(db,table,fields,first):
    return iter(db.execute(f"SELECT start,end,{fields} FROM CUPTI_ACTIVITY_KIND_{table} "
                           "WHERE end>? ORDER BY start",(first,)))


def windows(db,spans,table,fields):
    stream = records(db,table,fields,spans[0][0])
    pending = []
    row = next(stream,None)
    for a,b in spans:
        while row and row[0]<b:
            pending.append(row)
            row = next(stream,None)
        batch = []
        carry = []
        for start,end,*rest in pending:
            if end>a:
                if table=="MEMCPY" and start<a:
                    rest[-1] = 0  # count bytes only at the start
                batch.append((max(a,start),min(end,b),*rest))
            if end>b:
                carry.append((start,end,*rest))
        yield batch
        pending = carry


def partition(a,b,kernels,others,copies,clears,sync,prior):
    # CUDA synchronization time includes GPU work. Only charge a host wait
    # separately where no kernel, copy or memory clear was in flight.
    points = [(b,0,"")]
    costs = Counter(wall_ns=b-a,sync_ns=sum(y-x for x,y in sync))
    ops = defaultdict(Counter)
    for x,y,name,*_ in kernels:
        ops[name].update(calls=1,kernel_ns=y-x)
        points.extend(((x,1,name),(y,-1,name)))
    for x,y,_,_,_,cid in others:
        label = prior[cid]
        points.extend(((x,1,label),(y,-1,label)))
    for x,y,kind,size in copies:
        costs[{1:"h2d_bytes",2:"d2h_bytes",8:"d2d_bytes"}[kind]] += size
    for x,y,*_ in copies+clears:
        points.extend(((x,1,"#copy"),(y,-1,"#copy")))
    for x,y in sync:
        points.extend(((x,1,"#sync"),(y,-1,"#sync")))
    last = a
    active = Counter()
    running = moving = waiting = publishing = rollback = 0
    first = min(kernels)[0]
    final = max(r[1] for r in kernels)
    for pos,delta,name in sorted(points):
        d = pos-last
        if d:
            if publishing:
                costs["publish_ns"] += d
            if rollback:
                costs["rollback_ns"] += d
            if publishing and rollback:
                costs["prior_overlap_ns"] += d
            if running:
                key = next(iter(active)) if running==1 else "overlap"
                ops[key]["exclusive_ns"] += d
                costs["busy_ns"] += d
                if moving:
                    costs["copy_during_ns"] += d
                if publishing or rollback:
                    costs["other_during_ns"] += d
            elif publishing or rollback:
                costs["other_only_ns"] += d
            elif moving:
                costs["copy_only_ns"] += d
            else:
                costs["idle_ns"] += d
                if waiting:
                    costs["sync_idle_ns"] += d
                if pos<=first:
                    costs["lead_ns"] += d
                if last>=final:
                    costs["tail_ns"] += d
        last = pos
        if name=="#copy":
            moving += delta
        elif name=="#publish":
            publishing += delta
        elif name=="#rollback":
            rollback += delta
        elif name=="#sync":
            waiting += delta
        elif delta:
            running += delta
            active[name] += delta
            if not active[name]:
                del active[name]
    assert not (active or running or moving or waiting or publishing or rollback)
    return costs,ops


def analyze(index,db):
    case = CASES[index]
    strings = dict(db.execute("SELECT id,value FROM StringIds"))
    spans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='target verify' ORDER BY start"))
    ref = [r for r in read(B/"v179-trials.csv") if r["label"]==LABELS[index]]
    turns = [i for i,r in enumerate(ref) for _ in range(int(r["rounds"]))]
    assert len(spans)==len(turns)==(2429 if index==2 else 507)
    features = list(db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text IN "
                               "('accepted features','verification rollback') ORDER BY start"))
    prior = {}
    for x,y,c,i in records(db,"RUNTIME","correlationId,nameId",spans[0][0]):
        if strings[i].startswith("cudaGraphLaunch"):
            j = bisect_right(features,(x,float("inf")))-1
            if j>=0 and y<=features[j][1]:
                prior[c] = "#publish" if features[j][2]=="accepted features" else "#rollback"
    streams = (windows(db,spans,"KERNEL","shortName,graphId,gridY,correlationId"),
               windows(db,spans,"MEMCPY","copyKind,bytes"),windows(db,spans,"MEMSET","bytes"),
               windows(db,spans,"RUNTIME","nameId"))
    tags,graphs = [],set()
    by_op = defaultdict(Counter)
    for step,((a,b),turn,rows,copies,clears,calls) in enumerate(zip(spans,turns,*streams,strict=True)):
        kernels = [(x,y,strings[i],g,w,c) for x,y,i,g,w,c in rows]
        launches = [(x,y) for x,y,i in calls if strings[i].startswith("cudaGraphLaunch")]
        sync = [(x,y) for x,y,i in calls if "Synchronize" in strings[i]]
        assert len(sync)==1 and len(launches)==1,(step,[strings[i] for _,_,i in calls])
        last, = [k for k in kernels if k[2]=="candidates"]
        width = last[4]
        graphs.add(last[3])
        others = [r for r in kernels if r[3]!=last[3]]
        if others:
            assert index==2 and width==1 and all(r[5] in prior for r in others),step
        kernels = [r for r in kernels if r[3]==last[3]]
        assert last[1]==max(r[1] for r in kernels) and width in WIDTHS
        costs,ops = partition(a,b,kernels,others,copies,clears,sync,prior)
        costs["launch_ns"] = launches[0][1]-launches[0][0]
        for name,op in ops.items():
            by_op[turn,width,name].update(op)
        tags.append(dict(case=case,turn=turn,step=step,width=width,nodes=len(kernels),
                         **{key:costs[key] for key in FIELDS}))
    assert len(graphs)==6
    rows = [dict(case=case,turn=t,width=w,kernel=k,calls=c["calls"],kernel_ns=c["kernel_ns"],
                 exclusive_ns=c["exclusive_ns"]) for (t,w,k),c in sorted(by_op.items())]
    return tags,rows


def export(index):
    if index<2:
        base,_ = capture180.paths(index)
        capture180.validate_output(index)
    else:
        base = Path("profiles/v179-session")
    with closing(sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        meta = dict(db.execute("SELECT name,value FROM META_DATA_CAPTURE WHERE name LIKE 'PROCESS_0:%'"))
        if index<2:
            assert Path(meta["PROCESS_0:ARGUMENT_0"]).resolve()==Path(capture180.__file__).resolve()
            assert meta["PROCESS_0:ARGUMENT_1"]=="child" and int(meta["PROCESS_0:ARGUMENT_2"])==index
        return analyze(index,db)


def check():
    steps = read(B/"v180-rounds.csv")
    ops = read(B/"v180-kernels.csv")
    assert len(steps)==3443 and {r["case"] for r in ops}==set(CASES)
    seen = set()
    expected = defaultdict(Counter)
    review = defaultdict(Counter)
    for r in ops:
        key = r["case"],int(r["turn"]),int(r["width"])
        assert (*key,r["kernel"]) not in seen
        seen.add((*key,r["kernel"]))
        c = Counter({k:int(r[k]) for k in ("calls","kernel_ns","exclusive_ns")})
        assert min(c.values())>=0 and (r["kernel"]=="overlap" or c["exclusive_ns"]<=c["kernel_ns"])
        expected[key].update(c)
        if r["case"]=="review":
            review[key[2],r["kernel"]].update(c)
    for r in read(B/"v179-verification.csv"):
        c = review.pop((int(r["width"]),r["kernel"]))
        assert all(c[k]==int(r[k]) for k in ("calls","kernel_ns","exclusive_ns"))
    assert not review
    fixed = []
    for label,case in zip(LABELS,CASES,strict=True):
        group = [r for r in steps if r["case"]==case]
        assert len(group)==(2429 if case=="review" else 507)
        reference = {(int(r["run"]),int(r["width"])):int(r["rounds"]) for r in read(B/"v179-rounds.csv")
                     if r["label"]==label and int(r["rounds"])}
        counts = Counter()
        for i,r in enumerate(group):
            t,w = int(r["turn"]),int(r["width"])
            counts[t,w]+=1
            assert int(r["step"])==i and w in WIDTHS
            c = {k:int(r[k]) for k in FIELDS}
            assert min(c.values())>=0 and c["busy_ns"]+c["other_only_ns"]+c["copy_only_ns"]+c["idle_ns"]==c["wall_ns"]
            assert c["copy_during_ns"]<=c["busy_ns"] and c["sync_idle_ns"]<=min(c["sync_ns"],c["idle_ns"])
            assert c["other_during_ns"]==0
            assert c["other_only_ns"]==c["publish_ns"]+c["rollback_ns"]-c["prior_overlap_ns"]
            assert c["prior_overlap_ns"]<=min(c["publish_ns"],c["rollback_ns"])
            assert not c["other_only_ns"] or (case=="review" and w==1)
            assert c["lead_ns"]+c["tail_ns"]<=c["idle_ns"]
            e = expected[case,t,w]
            e["calls"]-=int(r["nodes"])
            e["exclusive_ns"]-=c["busy_ns"]
        assert counts==reference
        if case=="review":
            trials = [r for r in read(B/"v179-trials.csv") if r["label"]==label]
            assert Counter(int(r["turn"]) for r in group if int(r["publish_ns"]))=={
                i:int(r["skips"]) for i,r in enumerate(trials)}
            for r,old in zip(group,read(B/"v179-targets.csv"),strict=True):
                assert all(r[k]==old[k] for k in ("turn","step","width","nodes","busy_ns","launch_ns"))
                assert r["wall_ns"]==old["target_ns"]
        else:
            fixed.append([(r["turn"],r["width"],r["nodes"]) for r in group])
        print(case,"wall, kernel union, copies alone, copies during target, other only, other during target, no work, sync, sync idle (ms)",
              *(round(sum(int(r[k]) for r in group)/1e6,3) for k in FIELDS[:7]+FIELDS[9:11]))
        for width in (2,8):
            subset = [r for r in group if int(r["width"])==width]
            ns = sorted(int(r["wall_ns"]) for r in subset)
            print("width",width,"median p95 max ms",
                  *(round(x/1e6,3) for x in (median(ns),ns[(95*len(ns)-1)//100],max(ns))))
    assert fixed[0]==fixed[1] and all(c["calls"]==c["exclusive_ns"]==0 for c in expected.values())


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires both fixed and the v179 review profiles.")
    if sys.argv[1:]:
        data = [export(i) for i in range(3)]
        for i,suffix in enumerate(("rounds","kernels")):
            save(180,suffix,[r for pair in data for r in pair[i]])
    check()
