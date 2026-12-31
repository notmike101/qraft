"""Compare fork-to-join time, overlap and exclusive costs in full-reply traces."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import sys

from storage226 import save


def timeline(case,arm):
    split=arm=="split"
    prof=Path("profiles")/f"v263-{case}-{arm}"
    lines=prof.with_suffix(".err").read_text().splitlines()
    def last(key):
        s=[x for x in lines if x.startswith(key)][-1]
        return {k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",s)}
    stats=last("bank_steps=")
    assert stats["link_bytes"]==2301952*stats["misses"]
    stats.update(capacity=last("expert_cache ")["capacity"],free=last("run=")["free"])
    assert stats["free"]>=640*2**20 and f"overlap_cold_down={int(split)}" in lines
    counts=list(map(int,[s for s in lines if s.startswith("widths_123468 ")][-1].split()[1:]))
    assert sum(counts)==last("run=")["rounds"]
    with closing(sqlite3.connect(prof.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        def intervals(kernel):
            return db.execute("""SELECT start,end,gridY FROM CUPTI_ACTIVITY_KIND_KERNEL
              JOIN StringIds ON shortName=id WHERE value=? AND gridZ=? ORDER BY start""",
              (kernel,2 if kernel=="copyPlanes" else 1)).fetchall()
        copies,side,gate,down,tail=map(intervals,("copyPlanes","coldGate","tiledGate","panelDown","coldDownQ6"))
    n=40*sum(counts[1:])
    assert len(copies)==len(side)==len(gate)==len(down)==n and len(tail)==(n if split else 0)
    groups={w:Counter() for w in (2,3,4,6,8)}
    previous=0
    for i,((a,b,_),(c,d,_),(e,f,_),(g,h,y)) in enumerate(zip(copies,side,gate,down,strict=True)):
        assert previous<min(b,f) and b<d and f<h
        width=y//8
        if split:
            x,z,_=tail[i]
            assert d<z
        else:
            x=z=d
            assert d<h
        # GPU timestamps can overlap slightly at dependent boundaries. Count
        # overlaps with actual side work only, never with an idle gap.
        def overlap(left,right):
            return max(0,min(h,right)-max(g,left))
        exposed=max(0,d-f)
        groups[width].update(calls=1,side_late_50us=int(exposed>50000),
            fork_to_finish_ns=max(h,z)-min(a,e),gate_ns=f-e,copy_ns=b-a,cold_gate_ns=d-c,
            main_down_ns=h-g,cold_down_ns=z-x,main_down_over_copy_ns=overlap(a,b),
            main_down_over_cold_gate_ns=overlap(c,d),both_down_ns=overlap(x,z),
            final_side_tail_ns=max(0,z-h))
        previous=max(h,z)
    for (width,group),steps in zip(groups.items(),counts[1:],strict=True):
        assert group["calls"]==40*steps
        yield dict(case=case,arm=arm,width=width,**stats,**group)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    case=sys.argv[1]
    rows=[]
    for arm in ("base","split"):
        data=list(timeline(case,arm))
        print(arm,data[0]["capacity"],data[0]["misses"],*(round(sum(r[k] for r in data)/1e6,3) for k in
              ("fork_to_finish_ns","main_down_over_copy_ns","main_down_over_cold_gate_ns","cold_down_ns")))
        rows+=data
    save(f"benchmarks/v263-{case}-forks.csv",rows)
