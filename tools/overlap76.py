"""Locate exposed weight copies on the Nsight Systems timeline for the two sweep schedules."""
from contextlib import closing
import sqlite3
import sys

from opening58 import B, read
from session76 import VERSIONS
from sweep76 import save


def uncovered(begin,end,stream):
    # Merge the union before intersecting a copy with each API interval.
    cursor = begin
    for a,b in stream:
        if b<=cursor:
            continue
        if a>=end:
            break
        if cursor<a:
            yield cursor,a
        cursor = max(cursor,b)
    if cursor<end:
        yield cursor,end


def timeline(db,start,stop):
    kernels = iter(db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL
                       WHERE start>=? AND end<=? ORDER BY start""",(start,stop)))
    item = next(kernels,None)
    copies = list(db.execute("""SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE copyKind=1 AND start>=? AND end<=? ORDER BY start""",(start,stop)))
    calls = list(db.execute("""SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME k
                   JOIN StringIds s ON k.nameId=s.id WHERE k.start<? AND k.end>?
                   AND s.value LIKE 'cuda%' ORDER BY k.start""",(stop,start)))
    prev = start
    for index,(a,b,size) in enumerate(copies):
        assert prev<=a<b<=stop
        intervals = []
        while item and item[0]<b:
            if item[1]>a:
                intervals.append(item)
            if item[1]>b:
                break
            item = next(kernels,None)
        holes = list(uncovered(a,b,intervals))
        gap = sum(y-x for x,y in holes)
        rows = [r for r in calls if r[0]<b and a<r[1]]
        def during(name):
            return sum(max(0,min(y,v)-max(x,u)) for x,y in holes for u,v,s in rows if s.startswith(name))
        api = {k:during(v) for k,v in (("capture","cudaStreamBeginCapture"),("instantiate","cudaGraphInstantiate"),
                                       ("launch","cudaGraphLaunch"),("copy","cudaMemcpyAsync"))}
        assert sum(api.values())<=gap
        yield dict(copy=index,kind="input" if index==1 else "weight",payload=size,
                   offset_ns=a-start,elapsed_ns=b-a,exposed_ns=gap,**{k+"_ns":v for k,v in api.items()})
        prev = b


def export(versions=VERSIONS):
    for version,base in versions.items():
        uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            scans = list(db.execute("""SELECT start,end FROM NVTX_EVENTS
                              WHERE text='prefill layer sweep' ORDER BY start"""))
            for (a,b),span in zip(scans,read(B/f"v{version}-sweeps.csv"),strict=True):
                for row in timeline(db,a,b):
                    yield dict(version=version,start_token=span["start_token"],**row)


def check(versions=VERSIONS,table="v76-overlap.csv"):
    data = iter(read(B/table))
    for version in versions:
        for span in read(B/f"v{version}-sweeps.csv"):
            group = []
            for i in range(16):
                r = next(data)
                assert (int(r["version"]),r["start_token"],int(r["copy"]))==(version,span["start_token"],i)
                assert r["kind"]==("input" if i==1 else "weight")
                assert int(r["payload"])==(int(span["chunks"])*256*2308 if i==1 else 486539264)
                assert 0<=int(r["exposed_ns"])<=int(r["elapsed_ns"])
                assert sum(int(r[k+"_ns"]) for k in ("capture","instantiate","launch","copy"))<=int(r["exposed_ns"])
                assert int(r["offset_ns"])+int(r["elapsed_ns"])<=int(span["span_ns"])
                group.append(r)
            for k,source in (("payload","h2d_bytes"),("elapsed_ns","h2d_ns"),("exposed_ns","h2d_outside_ns")):
                assert sum(int(r[k]) for r in group)==int(span[source])
            print(version,span["start_token"],"ms first two / remaining / capture / instantiate / launch / copy",
                  round(sum(int(r["exposed_ns"]) for r in group[:2])/1e6,3),
                  *(round(sum(int(r[k+"_ns"]) for r in group[2:])/1e6,3)
                    for k in ("exposed","capture","instantiate","launch","copy")))
    assert next(data,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("overlap",list(export()))
    else:
        assert len(sys.argv)==1
    check()
