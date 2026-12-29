"""Exposure of 16-route down products across two complete coding reviews."""
from contextlib import closing
import sqlite3
import sys

from opening58 import B, read
from route_cost import capture, verify
from session192 import VERSIONS
from tiles94 import save


def exposure(db,a,b):
    # Clip crossing transfers too. A nanosecond with both a kernel and
    # a copy belongs to the concurrent-kernel bucket only.
    kernels = db.execute("""SELECT start,end,shortName,gridX,gridY FROM CUPTI_ACTIVITY_KIND_KERNEL
                            WHERE start<? AND end>?""",(b,a))
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    events = []
    targets = []
    for s,e,k,x,y in kernels:
        hit = names[k]=="project" and x==128 and y in (816,1072)
        if hit:
            targets.append((s,e,y))
        kind = 0 if hit else 1
        events.extend(((max(a,s),kind,1),(min(b,e),kind,-1)))
    for table in ("MEMCPY","MEMSET"):
        for s,e in db.execute(f"""SELECT start,end FROM CUPTI_ACTIVITY_KIND_{table}
                                  WHERE start<? AND end>?""",(b,a)):
            events.extend(((max(a,s),2,1),(min(b,e),2,-1)))
    state = [0]*3
    last = a
    selected = iter(sorted(targets))
    for t,k,d in sorted(events):
        if state[0]:
            bucket = 2 if state[1] else (1 if state[2] else 0)
            times[bucket] += t-last
        state[k] += d
        if k==0:
            if d>0:
                assert state[0]==1
                start,end,grid = next(selected)
                assert start==t
                times = [0]*3
            else:
                assert t==end and sum(times)==end-start
                yield grid,end-start,*times
        last = t
    assert state==[0]*3 and next(selected,None) is None


def layout(version):
    counts = {(int(r["start"]),int(r["parts"]),int(r["layer"]),int(r["window"])):
              2*int(r["tiles32"])+int(r["tiles16"]) for r in read(B/"v183-tiles.csv")}
    for sweep in read(B/f"v{version}-sweeps.csv"):
        start = int(sweep["start_token"])
        full,left = divmod(int(sweep["chunks"]),8)
        groups = [(start,8,j) for j in range(full)]
        if left>=6:
            groups.append((start+full*2048,6,0))
        # The first twelve grouped layers sweep the input independently.
        # Layers 14 through 39 then share one window before advancing.
        order = [(l,g) for l in range(2,14) for g in groups]
        order.extend((l,g) for g in groups for l in range(14,40))
        for i,(layer,(pos,n,j)) in enumerate(order):
            pairs = counts.pop((pos,n,layer,j))
            assert 0<pairs<=(n*256+96)//2
            yield dict(version=version,start_token=start,ordinal=i,layer=layer,position=pos+j*n*256,
                       chunks=n,gate=4 if layer<24 else 5,down=5 if layer<16 else 6,pairs=pairs)
    assert not counts


def extract(version,path):
    stages = list(capture(path,version,mixed=True))
    verify(stages,version,mixed=True)
    if version==147:
        assert [{k:str(v) for k,v in r.items()} for r in stages]==read(B/"v147-stages.csv")
    with closing(sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        spans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start"))
        assert len(spans)==3
        times = (t for a,b in spans for t in exposure(db,a,b))
        for meta,r,(grid,ns,alone,copies,busy) in zip(layout(version),stages,times,strict=True):
            assert all(int(r[k])==meta[k] for k in ("start_token","ordinal","gate","down","chunks"))
            assert grid==(meta["chunks"]*256+96)//2 and ns==r["down16_ns"]
            yield dict(**meta,span_ns=r["span_ns"],summed_ns=ns,alone_ns=alone,copy_ns=copies,other_ns=busy)


def check():
    data = iter(read(B/"v194-down.csv"))
    for version in VERSIONS:
        rows = []
        for meta in layout(version):
            row = {k:int(v) for k,v in next(data).items()}
            assert all(row[k]==v for k,v in meta.items())
            assert row["span_ns"]>row["summed_ns"]>0
            parts = [row[k+"_ns"] for k in ("alone","copy","other")]
            assert min(parts)>=0 and sum(parts)==row["summed_ns"]
            rows.append(row)
        for ref in read(B/f"v{version}-shapes.csv"):
            if ref["kernel"]=="project" and ref["grid_y"] in ("816","1072"):
                cells = [r for r in rows if r["start_token"]==int(ref["start_token"]) and
                         r["chunks"]*128+48==int(ref["grid_y"])]
                assert len(cells)==int(ref["calls"])
                assert sum(r["summed_ns"] for r in cells)==int(ref["elapsed_ns"])
        assert len(rows)==3572
        for n in (8,6):
            for fmt in (5,6):
                group = [r for r in rows if r["down"]==fmt and r["chunks"]==n]
                print(version,n,fmt,len(group),sum(r["pairs"] for r in group),
                      *(round(sum(r[k+"_ns"] for r in group)/1e9,6)
                        for k in ("summed","alone","copy","other","span")))
    assert next(data,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires v147 and v192 Systems captures.")
    if sys.argv[1:]:
        save(194,"down",[r for v,path in VERSIONS.items() for r in extract(v,path)])
    check()
