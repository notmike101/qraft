"""Separate Q8 projections with identical short names and grid dimensions."""
from contextlib import closing
import re
import sqlite3
from statistics import median
import sys

from opening58 import B, read
import session142

SHAPES = ((2048,12288,30),(2048,8192,10),(4096,2048,40))


def periods(version,base):
    uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    pattern = (r"void zippedPrompt<\(int\)(2048|4096), \(int\)4, \(int\)4, \(int\)16, \(int\)4, \(int\)3,"
               if version in (131,147) else r"void byte_q8::product<\(int\)(2048|4096), \(int\)5>")
    with closing(sqlite3.connect(uri,uri=True)) as db:
        ids = {}
        for idx,s in db.execute("SELECT id,value FROM StringIds WHERE value LIKE 'void %'"):
            if (match:=re.match(pattern,s)):
                ids[idx] = int(match[1])
        assert sorted(ids.values())==[2048,4096]
        sweeps = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start"))
        totals = read(B/f"v{version}-products.csv")
        samples = {(n,m):[] for n,m,_ in SHAPES}
        for (a,b),span in zip(sweeps,read(B/f"v{version}-sweeps.csv"),strict=True):
            rows = {key:[] for key in samples}
            for start,end,key,z in db.execute("""SELECT start,end,demangledName,gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL
                    WHERE start>=? AND end<=? AND gridX=4 AND gridY=16 AND demangledName IN (?,?)
                    ORDER BY start""",(a,b,*ids)):
                shape = (ids[key],z*64)
                if shape in rows:
                    rows[shape].append((start,end))
            for n,m,count in SHAPES:
                group = rows[n,m]
                ref, = (r for r in totals if r["start_token"]==span["start_token"] and
                        (int(r["inputs"]),int(r["outputs"]))==(n,m))
                assert len(group)==count*int(span["chunks"])==int(ref["calls"])
                assert sum(t-s for s,t in group)==int(ref["elapsed_ns"])
                samples[n,m].extend(group)
        first,last = sweeps[0][0],sweeps[-1][1]
        for zone,center in (("early",first+5e9),("middle",(first+last)/2),("late",last-5e9)):
            for (n,m),calls in samples.items():
                times = sorted(t-s for s,t in calls if s>=center-5e9 and t<=center+5e9)
                yield dict(version=version,phase=zone,inputs=n,outputs=m,calls=len(times),
                           median_ns=median(times),p10_ns=times[len(times)//10],p90_ns=times[len(times)*9//10])


def check(data,version=142):
    runs = [(v,phase,n,m) for v in (147 if version==149 else 131,version) for phase in ("early","middle","late") for n,m,_ in SHAPES]
    for (v,phase,n,m),r in zip(runs,data,strict=True):
        assert (int(r["version"]),r["phase"],int(r["inputs"]),int(r["outputs"]))==(v,phase,n,m)
        assert int(r["calls"])>0 and 0<float(r["p10_ns"])<=float(r["median_ns"])<=float(r["p90_ns"])
    for a,b in zip(data[:9],data[9:],strict=True):
        print(a["phase"],a["inputs"],a["outputs"],"median us",float(a["median_ns"])/1e3,float(b["median_ns"])/1e3)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"],["143"],["143","export"],["149"],["149","export"]):
        raise SystemExit("Enable assertions. Use [143|149] [export] with archived Systems traces for export.")
    session = session142
    if sys.argv[1:2]==["143"]:
        import session143 as session
    elif sys.argv[1:2]==["149"]:
        import session149 as session
    version = max(session.VERSIONS)
    if "export" in sys.argv:
        data = [r for v,base in session.VERSIONS.items() for r in periods(v,base)]
        check(data,version)
        session.save("phase",data)
    else:
        check(read(B/f"v{version}-phase.csv"),version)
