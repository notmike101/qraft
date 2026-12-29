"""Partition graph setup against observed GPU work in full review sweeps."""
from collections import Counter
from contextlib import closing
import sqlite3
import sys

from opening58 import B, read
from overlap162 import CAPTURES
from tiles94 import save
from window152 import proposed


def schedule(version):
    seen = set()
    for sweep,sizes in proposed(True,version in (154,162)):
        # At stop=14 a graph includes the entire resident suffix.
        keys = [(l,1) for l in (0,1) for _ in range(sweep["chunks"])]
        keys.extend((l,n) for l in range(2,15) for n in sizes)
        for i,key in enumerate(keys):
            yield 256*sweep["start"],i,*key,int(key not in seen)
            seen.add(key)
    assert len(seen)==41


def activity(db,start,end):
    # Partition each sweep once. Copies overlapping kernels count as kernel time.
    events = [(end,0,0)]
    for table,kernel in (("KERNEL",1),("MEMCPY",0),("MEMSET",0)):
        query = f"SELECT start,end FROM CUPTI_ACTIVITY_KIND_{table} WHERE start>=? AND end<=?"
        for a,b in db.execute(query,(start,end)):
            events.append((a,1,kernel))
            events.append((b,-1,kernel))
    active = kernels = 0
    prev = start
    for t,delta,k in sorted(events):
        if prev<t:
            yield prev,t,"kernel" if kernels else "copy" if active else "idle"
        active += delta
        kernels += delta*k
        prev = t
    assert active==kernels==0


def exposed(version,sweep):
    # The timeline also includes memset, which the sweep transfer report omits.
    series = 154 if version in (147,154) else 162
    row, = (r for r in read(B/f"v{series}-timeline.csv") if int(r["version"])==version
            and r["start_token"]==sweep["start_token"] and r["family"]=="no_kernel")
    return int(row["alone_ns"]),int(row["with_copy_ns"])


def export(version):
    uri = CAPTURES[version].with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    launches = iter(schedule(version))
    with closing(sqlite3.connect(uri,uri=True)) as db:
        scans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start"))
        for (start,end),sweep in zip(scans,read(B/f"v{version}-sweeps.csv"),strict=True):
            assert end-start==int(sweep["span_ns"])
            steps = list(activity(db,start,end))
            sums = Counter()
            for a,b,kind in steps:
                sums[kind] += b-a
            assert sums["kernel"]==int(sweep["busy_ns"])
            assert (sums["idle"],sums["copy"])==exposed(version,sweep)
            query = """SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME k
                       JOIN StringIds s ON k.nameId=s.id WHERE k.start>=? AND k.start<?
                       AND (s.value LIKE 'cudaGraph%' OR s.value LIKE 'cudaStream%Capture%')
                       ORDER BY k.start"""
            events = iter((a,b,s.split("_")[0]) for a,b,s in db.execute(query,(start,end)))
            pos = 0
            prev = start
            for i,event in enumerate(events):
                token,index,layer,width,new = next(launches)
                assert int(sweep["start_token"])==token and i==index
                if new:
                    assert event[2]=="cudaStreamBeginCapture"
                    close,create,destroy,launch = [next(events) for _ in range(4)]
                    assert (close[2],create[2],destroy[2])==("cudaStreamEndCapture","cudaGraphInstantiate","cudaGraphDestroy")
                    bounds = [("capture",event[0],close[1]),("instantiate",*create[:2]),("destroy",*destroy[:2])]
                    event = launch
                else:
                    bounds = []
                assert event[2]=="cudaGraphLaunch"
                # Record first submissions and repeated submissions separately.
                bounds.append(("launch",*event[:2]))
                for name,a,b in bounds:
                    assert prev<=a<=b<=end
                    prev = b
                    times = Counter()
                    while pos<len(steps) and steps[pos][0]<b:
                        u,v,kind = steps[pos]
                        times[kind] += max(0,min(v,b)-max(u,a))
                        if v>b:
                            break
                        pos += 1
                    assert sum(times.values())==b-a
                    yield dict(version=version,start_token=token,idx=i,layer=layer,chunks=width,
                               new=new,phase=name,elapsed_ns=b-a,kernel_ns=times["kernel"],
                               copy_ns=times["copy"],idle_ns=times["idle"])
    assert next(launches,None) is None


def aggregate(version):
    # Compress repeated launch records only. Each key retains its own setup.
    groups = {}
    for r in export(version):
        key = tuple(r[k] for k in ("version","start_token","layer","chunks","new","phase"))
        if key not in groups:
            groups[key] = {k:x for k,x in r.items() if k!="idx" and not k.endswith("_ns")}
            groups[key].update(calls=0,elapsed_ns=0,kernel_ns=0,copy_ns=0,idle_ns=0)
        g = groups[key]
        g["calls"] += 1
        for k in ("elapsed_ns","kernel_ns","copy_ns","idle_ns"):
            g[k] += r[k]
    yield from groups.values()


def check():
    data = read(B/"v168-graphs.csv")
    for version in CAPTURES:
        expected = Counter()
        for t,i,l,w,new in schedule(version):
            for phase in (("capture","instantiate","destroy","launch") if new else ("launch",)):
                expected[t,l,w,new,phase] += 1
        rows = [r for r in data if int(r["version"])==version]
        def total(rows,key):
            return sum(int(r[key+"_ns"]) for r in rows)
        for r in rows:
            key = tuple(int(r[k]) for k in ("start_token","layer","chunks","new"))+(r["phase"],)
            assert int(r["calls"])==expected.pop(key)
            parts = [int(r[k+"_ns"]) for k in ("kernel","copy","idle")]
            assert min(parts)>=0 and sum(parts)==int(r["elapsed_ns"])
        assert not expected
        for sweep in read(B/f"v{version}-sweeps.csv"):
            group = [r for r in rows if r["start_token"]==sweep["start_token"]]
            idle,copy = exposed(version,sweep)
            assert total(group,"idle")<=idle and total(group,"copy")<=copy
            assert total(group,"kernel")<=int(sweep["busy_ns"])
        for w in sorted({int(r["chunks"]) for r in rows}):
            group = [r for r in rows if int(r["chunks"])==w]
            setup = [r for r in group if r["phase"]!="launch"]
            launch = [r for r in group if r["phase"]=="launch"]
            print(version,w,"launches",sum(int(r["calls"]) for r in launch),
                  "setup ms total / kernel / copy / idle, launch idle",
                  *(round(total(setup,k)/1e6,4) for k in ("elapsed","kernel","copy","idle")),
                  round(total(launch,"idle")/1e6,4))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires the four local Systems traces.")
    if sys.argv[1:]:
        save(168,"graphs",[r for version in CAPTURES for r in aggregate(version)])
    check()
