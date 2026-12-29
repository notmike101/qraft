"""Match the eligible attention residual update and FFN mixer in every layer."""
from collections import Counter, defaultdict
from contextlib import closing
import sqlite3
import sys

from opening58 import B, read
from session114 import BASE
from tiles94 import save

STAGES = ("inject","normalize","downActivated","upCombined")


def stages(fused):
    return ("injectPacked",*STAGES[2:]) if fused else STAGES


def windows(db,a,b,n,fused):
    by_stream = defaultdict(list)
    for t,u,stream,k in db.execute("""SELECT k.start,k.end,k.streamId,s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            WHERE k.start>=? AND k.end<=? ORDER BY k.start""",(a,b)):
        by_stream[stream].append((k,t,u))
    stream, = (s for s,ops in by_stream.items() if any(k=="normalize" for k,_,_ in ops))
    ops = by_stream.pop(stream)
    indices = [i for i,(k,t,u) in enumerate(ops) if k in ("normalize","injectPacked")]
    assert len(indices)==2*n
    # Each chunk invokes attention and FFN in that order. An injection
    # before an attention mixer in a different chunk is not eligible.
    targets = {}
    span = gap = overlap = 0
    labels = stages(fused)
    for i,j in zip(indices[::2],indices[1::2],strict=True):
        assert i+3<j and tuple(k for k,_,_ in ops[i:i+3])==STAGES[1:]
        first = j if fused else j-1
        assert tuple(k for k,_,_ in ops[first:j+3])==labels
        assert ops[first-1][0]=="zippedPrompt"
        for stage,name in enumerate(labels):
            targets[first+stage] = name
        span += ops[j+2][2]-ops[first][1]
        delta = 0 if fused else ops[j][1]-ops[j-1][2]
        gap += max(0,delta)
        overlap += max(0,-delta)
    assert len(targets)==len(labels)*n
    # Nsight reports short overlaps even at dependent launches on the
    # same stream. Count exclusive time only when exactly one kernel runs.
    points = []
    for i,(_,t,u) in enumerate(ops):
        stage = targets.get(i,"other")
        points.extend(((t,1,stage),(u,-1,stage)))
    for other in by_stream.values():
        for k,t,u in other:
            points.extend(((t,1,"other"),(u,-1,"other")))
    for table in ("MEMCPY","MEMSET"):
        for t,u in db.execute(f"SELECT start,end FROM CUPTI_ACTIVITY_KIND_{table} WHERE start<? AND end>?",(b,a)):
            points.extend(((t,1,"copy"),(u,-1,"copy")))
    active = Counter()
    counters = defaultdict(Counter)
    prev = a
    for t,d,k in sorted(points):
        if t>prev:
            for stage in labels:
                if active[stage]:
                    assert active[stage]==1
                    row = counters[stage]
                    row["summed_ns"] += t-prev
                    if sum(active.values())-active["copy"]==1:
                        row["exclusive_ns"] += t-prev
                        if not active["copy"]:
                            row["alone_ns"] += t-prev
        active[k] += d
        prev = t
    assert not any(active.values())
    return counters,span,gap,overlap


def capture(base=BASE,version=114,fused=False):
    uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        scans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start"))
        for (a,b),sweep in zip(scans,read(B/f"v{version}-sweeps.csv"),strict=True):
            assert b-a==int(sweep["span_ns"])
            n = 40*int(sweep["chunks"])
            costs,span,gap,overlap = windows(db,a,b,n,fused)
            labels = stages(fused)
            for stage in labels:
                c = costs[stage]
                yield dict(start_token=sweep["start_token"],stage=stage,calls=n,
                           summed_ns=c["summed_ns"],exclusive_ns=c["exclusive_ns"],alone_ns=c["alone_ns"],
                           complete_ns=span if stage==labels[0] else "",
                           handoff_ns=gap if stage==labels[0] else "",
                           overlap_ns=overlap if stage==labels[0] else "")


def check():
    rows = read(B/"v116-windows.csv")
    assert len(rows)==12
    for sweep in read(B/"v114-sweeps.csv"):
        part = [r for r in rows if r["start_token"]==sweep["start_token"]]
        assert tuple(r["stage"] for r in part)==STAGES
        for r in part:
            assert int(r["calls"])==40*int(sweep["chunks"])
            assert 0<int(r["alone_ns"])<=int(r["exclusive_ns"])<=int(r["summed_ns"])
            ref, = (t for t in read(B/"v114-shapes.csv") if t["start_token"]==r["start_token"]
                    and t["kernel"]==r["stage"])
            assert int(ref["calls"])==2*int(r["calls"]) and int(ref["elapsed_ns"])>int(r["summed_ns"])
        total = int(part[0]["complete_ns"])
        gap,overlap = (int(part[0][k]) for k in ("handoff_ns","overlap_ns"))
        assert 0<=gap<total and 0<=overlap<total
        assert sum(int(r["exclusive_ns"]) for r in part)+gap<=total
    for stage in STAGES:
        part = [r for r in rows if r["stage"]==stage]
        assert sum(int(r["calls"]) for r in part)==30040
        print(stage,"summed, exclusive, no copy s",
              *(round(sum(int(r[k]) for r in part)/1e9,6) for k in ("summed_ns","exclusive_ns","alone_ns")))
    print("full span, handoff gap and overlap s",
          *(sum(int(r[k] or 0) for r in rows)/1e9 for k in ("complete_ns","handoff_ns","overlap_ns")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires the v114 trace.")
    if sys.argv[1:]:
        save(116,"windows",list(capture()))
    check()
