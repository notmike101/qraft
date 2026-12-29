"""Measure which expert branch finishes last in verification and tool ingestion."""
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import sqlite3
import sys

from opening58 import B, read
from session192 import VERSIONS
from tiles94 import save

NAMES = ("lookupBank","copyPlanes","coldGate","tiledGate","panelDown")
WIDTHS = (2,3,4,6,8)


def intervals(db,version):
    spans = []
    for (a,b),r in zip(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='target verify' ORDER BY start"),
                       read(B/f"v{version}-targets.csv"),strict=True):
        assert b-a==int(r["target_ns"])
        if int(r["width"])>1:
            spans.append((a,b,"verify",int(r["turn"]),int(r["width"]),1))
    turns = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='known input' ORDER BY start")
    for idx,((a,b),rows) in enumerate(zip(turns,(600,744,744),strict=True),1):
        spans.append((a,b,"known",idx,8,rows//8))
    spans.sort()
    assert all(left[1]<=right[0] for left,right in zip(spans,spans[1:]))
    return spans


def capture(db,version):
    spans = intervals(db,version)
    starts = [r[0] for r in spans]
    names = {i:s for i,s in db.execute("SELECT id,value FROM StringIds") if s in NAMES}
    assert set(names.values())==set(NAMES)
    query = """SELECT start,end,shortName,gridX,gridY,gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL
               WHERE start>=? AND shortName IN ("""+",".join("?" for _ in names)+") ORDER BY start"
    by_span = [defaultdict(list) for _ in spans]
    for a,b,k,x,y,z in db.execute(query,(starts[0],*names)):
        i = bisect_right(starts,a)-1
        if a>=spans[i][1]:
            continue
        assert b<=spans[i][1] and a<b
        if names[k]=="copyPlanes":
            assert (x,y,z)==(8,1,2)
        by_span[i][names[k]].append((a,b))
    totals = defaultdict(Counter)
    for (a,b,kind,turn,width,batches),series in zip(spans,by_span,strict=True):
        assert all(len(series[key])==40*batches for key in NAMES)
        prior = a
        for j,(lookup,copy,cold,hot,down) in enumerate(zip(*(series[k] for k in NAMES),strict=True)):
            # Nsight kernel boundaries can overlap slightly even for dependent nodes.
            assert prior<lookup[1]<=min(copy[1],hot[1]) and copy[1]<cold[1]
            assert max(cold[1],hot[1])<down[1]
            prior = down[1]
            def duration(interval):
                return interval[1]-interval[0]
            def overlap(interval):
                return max(0,min(hot[1],interval[1])-max(hot[0],interval[0]))
            lag = cold[1]-hot[1]
            join = max(cold[1],hot[1])
            totals[kind,turn,width,j%40].update(
                calls=1,copy_ns=duration(copy),cold_ns=duration(cold),hot_ns=duration(hot),
                down_ns=duration(down),copy_overlap_ns=overlap(copy),cold_overlap_ns=overlap(cold),
                fork_ns=join-min(hot[0],copy[0]),cold_last=int(lag>0),cold_tail_ns=max(0,lag),
                hot_tail_ns=max(0,-lag),late_50us=int(lag>50000),
                join_gap_ns=max(0,down[0]-join),join_overlap_ns=max(0,join-down[0]))
    for (kind,turn,width,layer),counts in sorted(totals.items()):
        yield dict(version=version,phase=kind,turn=turn,width=width,layer=layer,**counts)


def extract():
    for version,base in VERSIONS.items():
        uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            yield from capture(db,version)


def check():
    data = read(B/"v196-joins.csv")
    expected = 0
    for v in VERSIONS:
        grouped = defaultdict(Counter)
        keys = Counter((int(r["turn"]),int(r["width"])) for r in read(B/f"v{v}-targets.csv") if r["width"]!="1")
        groups = {("verify",t,w):n for (t,w),n in keys.items()}
        for turn,n in enumerate((75,93,93),1):
            groups["known",turn,8] = n
        want = {(*key,l):n for key,n in groups.items() for l in range(40)}
        expected += len(want)
        for row in data:
            if int(row["version"])!=v:
                continue
            phase = row["phase"]
            r = {k:int(val) for k,val in row.items() if k!="phase"}
            w = r["width"]
            assert r["calls"]==want.pop((phase,r["turn"],w,r["layer"]))
            assert min(r.values())>=0 and r["late_50us"]<=r["cold_last"]<=r["calls"]
            assert r["cold_tail_ns"]>=50000*r["late_50us"]
            assert r["copy_overlap_ns"]<=r["copy_ns"] and r["cold_overlap_ns"]<=r["cold_ns"]
            assert r["fork_ns"]>=max(r["hot_ns"]+r["cold_tail_ns"],r["cold_ns"]+r["hot_tail_ns"])
            grouped[phase,w].update(r)
        assert not want
        refs = {(int(r["width"]),r["kernel"]):r for r in read(B/f"v{v}-verification.csv")}
        for (phase,w),r in sorted(grouped.items()):
            if phase=="verify":
                for name,key in zip(NAMES[1:],("copy","cold","hot","down"),strict=True):
                    ref = refs[w,name]
                    assert r["calls"]==int(ref["calls"]) and r[key+"_ns"]==int(ref["kernel_ns"])
            print(v,phase,w,r["calls"],r["cold_last"],r["late_50us"],
                  *(round(r[k+"_ns"]/1e6,3) for k in ("fork","copy","cold","hot","cold_tail","hot_tail")))
    assert len(data)==expected


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export uses the original Systems databases.")
    if sys.argv[1:]:
        save(196,"joins",list(extract()))
    check()
