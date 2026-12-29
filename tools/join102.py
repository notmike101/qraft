"""Check exact CUDA graph replays and separate overlap from joined latency."""
from pathlib import Path
import sqlite3
from statistics import median
import sys

import index98
import issue90
from opening58 import B, digest, read
from order92 import SQUARE
from strip73 import identity
from tiles94 import save

EXE = Path("build/join102/join_query.exe")
BINARY = "2f135b33b27f398d76f751437818d455f615f998162c24d3e1765524252c3ba6"
QUERIES = {38400:(38400,3),116736:(116736,7),190464:(181248,15)}
CASES = [(t,l,*QUERIES[t]) for t,l in index98.CASES]


def samples():
    assert digest(EXE.read_bytes())==BINARY
    log = Path("results/v102-memcheck.log").read_text()
    assert "ERROR SUMMARY: 0 errors" in log
    for (t,l,q,k),r in zip(CASES,read(B/"v98-samples.csv"),strict=True):
        assert digest((index98.SAMPLES/f"{t}-{l}.bin").read_bytes())==r["sha256"]
        link, = [row for row in read(B/"v90-compute.csv") if (int(row["token"]),int(row["layer"]))==(q,k)]
        assert digest((issue90.SAMPLES/f"{q}-{k}-2048-8192.bin").read_bytes())==link["sample_sha256"]
        assert f"{t},{l},{q},{k},131072,2097152" in log
    for seed in (102,103):
        base = Path(f"results/v102-join-{seed}")
        identity(base,BINARY)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summary(rows):
    data = iter(rows)
    for seed in (102,103):
        groups = {key:[] for key in CASES}
        for p in range(24):
            offset = (seed+p)%4
            order = SQUARE[3-offset if seed%2 else offset]
            for key in CASES[::-1] if seed%2 else CASES:
                times = {}
                for j,a in enumerate(order):
                    r = next(data)
                    fields = "seed token layer query_token query_layer pass slot arm".split()
                    assert tuple(int(r[f]) for f in fields)==(seed,*key,p,j,a)
                    assert min(int(r[f]) for f in ("before_mhz","after_mhz"))>0
                    times[a] = float(r["us"])
                    assert 0<times[a]<1e6
                groups[key].append((order,times))
        for (t,l,q,k),group in groups.items():
            for arm in (1,2,3):
                def compare(reverse):
                    kept = [d for o,d in group if reverse is None or (o.index(arm)<o.index(0))==reverse]
                    assert len(kept)==(24 if reverse is None else 12)
                    c,a = (median(d[i] for d in kept) for i in (0,arm))
                    return c,a,round(100*(a/c-1),6)
                c,a,pct = compare(None)
                yield dict(seed=seed,token=t,layer=l,query_token=q,query_layer=k,arm=arm,
                           serial_us=c,joined_us=a,change_pct=pct,
                           serial_first_pct=compare(False)[2],parallel_first_pct=compare(True)[2])
    assert next(data,None) is None


def timelines():
    base = Path("profiles/v102-join")
    identity(base,BINARY)
    db = sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    launches = iter(db.execute("""
        SELECT value,start,end,gridX,gridY,gridZ,blockX
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        ORDER BY start
    """))
    previous = 0
    for t,l,q,k in CASES:
        for arm in range(4):
            for rep in range(4):
                g = {}
                for _ in range(3):
                    name,a,b,x,y,z,w = next(launches)
                    assert name not in g and previous<=a<b
                    assert (x,y,z,w)==dict(indexPanel=(16,128,1,128),parallelSelect=(256,1,1,512),
                                          zippedPrompt=(4,16,128,128))[name]
                    g[name] = a,b
                start = min(a for a,b in g.values())
                previous = max(b for a,b in g.values())
                row = dict(token=t,layer=l,arm=arm,rep=rep)
                for key,(a,b) in sorted(g.items()):
                    row[key+"_start_ns"] = a-start
                    row[key+"_end_ns"] = b-start
                yield row
    assert next(launches,None) is None
    db.close()


def check():
    rows = list(summary(read(B/"v102-join.csv")))
    assert [{k:str(x) for k,x in row.items()} for row in rows]==read(B/"v102-summary.csv")
    events = iter(read(B/"v102-timeline.csv"))
    costs = [[] for _ in range(4)]
    for t,l,q,k in CASES:
        for arm in range(4):
            for rep in range(4):
                row = next(events)
                assert [int(row[f]) for f in ("token","layer","arm","rep")]==[t,l,arm,rep]
                def times(name):
                    return int(row[name+"_start_ns"]),int(row[name+"_end_ns"])
                i,j = times("indexPanel")
                a,b = times("parallelSelect")
                x,y = times("zippedPrompt")
                # Preserve raw timestamps. Even adjacent nodes on the serial
                # stream show up to 128 ns of apparent intersection in this trace.
                assert min(i,x)==0 and i<j and a<b and x<y
                if arm==0:
                    assert i<a<x and j-a<=128 and b-x<=128
                    overlap = 0
                else:
                    assert j<=a and (arm!=1 or j<=x)
                    overlap = max(0,min(j,y)-max(i,x))+max(0,min(b,y)-max(a,x))
                costs[arm].append((j-i,b-a,y-x,overlap,max(b,y)))
    assert next(events,None) is None
    for arm,spans in enumerate(costs):
        print(arm,"profiled sums in ms, score, select, q, concurrent, elapsed",
              *(round(sum(col)/1e6,3) for col in zip(*spans)),
              "overlapping",sum(c[3]>0 for c in spans))
        if arm==0:
            continue
        cell = [r for r in rows if r["arm"]==arm]
        pct = [r["change_pct"] for r in cell]
        print("wins",sum(v<0 for v in pct),"of",len(pct),"min median max",
              *(round(f(pct),3) for f in (min,median,max)),
              "order",*(round(median(r[f] for r in cell),3) for f in ("serial_first_pct","parallel_first_pct")),
              "phase",*(round(median(r["change_pct"] for r in cell if r["token"]==t),3) for t in QUERIES))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(samples())
        stats = list(summary(data))
        spans = list(timelines())
        save(102,"join",data)
        save(102,"summary",stats)
        save(102,"timeline",spans)
    else:
        assert len(sys.argv)==1
    check()
