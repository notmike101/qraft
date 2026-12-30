"""Reconcile producer dispatch over both complete Systems traces and the live draft intervals."""
import bisect
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

from tiles94 import save
from opening58 import B, read

NAMES = ("embed","stageAccepted","publishAccepted","mergeRuns","draftTile","cast","rms",
         "conv","gate","rotate","stagedRms","stagedConv","stagedGate","normRotate")


def capture(v,names=NAMES):
    file = Path(f"profiles/v{v}-session.sqlite").resolve()
    with closing(sqlite3.connect(file.as_uri()+"?mode=ro",uri=True)) as db:
        spans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='draft' ORDER BY start"))
        assert len(spans)==1919 and all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
        ends = [b for a,b in spans]
        ids = {i:k for i,k in db.execute("SELECT id,value FROM StringIds") if k in names}
        query = ("SELECT start,end,shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE shortName IN ("+
                 ",".join("?" for _ in ids)+")")
        elapsed,calls,live,count = Counter(),Counter(),Counter(),Counter()
        for a,b,i in db.execute(query,tuple(ids)):
            k=ids[i]
            calls[k]+=1
            elapsed[k]+=b-a
            j=bisect.bisect_right(ends,a)
            if j<len(spans) and a>=spans[j][0] and b<=ends[j]:
                live[k]+=b-a
                count[k]+=1
        yield dict(version=v,kernel="draft_ranges",calls=len(spans),ns=sum(b-a for a,b in spans),
                   inside_calls="",inside_ns="")
        for k in names:
            yield dict(version=v,kernel=k,calls=calls[k],ns=elapsed[k],inside_calls=count[k],inside_ns=live[k])


def check():
    rows = read(B/"v220-draft.csv")
    arms = []
    for version in ("219","220"):
        data = {r["kernel"]:r for r in rows if r["version"]==version}
        assert set(data)==set(NAMES)|{"draft_ranges"}
        assert int(data["draft_ranges"]["calls"])==1919
        assert all(0<=int(data[k]["inside_calls"])<=int(data[k]["calls"]) and
                   0<=int(data[k]["inside_ns"])<=int(data[k]["ns"]) for k in NAMES)
        arms.append(Counter({k:int(data[k]["calls"]) for k in NAMES}))
        print(version,"live CPU draft spans ms",int(data["draft_ranges"]["ns"])/1e6,
              "summed cast and rotation ms",sum(int(data[k]["inside_ns"]) for k in ("cast","rotate"))/1e6)
    a,b=arms
    n,p=a["embed"],a["stageAccepted"]
    assert n==a["mergeRuns"]==6435 and p==2420 and a["publishAccepted"]==5*p
    # 46 casts per forward, retaining five after attention. Publications
    # previously converted the same normalized input twice for each layer.
    delta=Counter(stagedRms=11*n+p,stagedConv=10*n,stagedGate=5*n,normRotate=10*n+5*p,
                  rms=-21*n-6*p,conv=-10*n,gate=-5*n,rotate=-10*n-5*p,cast=-41*n-10*p)
    expected=a.copy()
    expected.update(delta)
    assert expected==b,(expected-b,b-expected)
    print(n,"forward evaluations including audit work,",p,"publications, removed launches",sum(a.values())-sum(b.values()))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export.")
    if sys.argv[1:]:
        save(220,"draft",[r for v in (219,220) for r in capture(v)])
    check()
