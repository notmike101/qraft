"""Partition the two Nsight traces into disjoint intervals in each prompt sweep."""
from collections import Counter, defaultdict
from contextlib import closing
import sqlite3
import sys

from fusion71 import save
from opening58 import B, read
from session69 import BASE as PRIOR
from session71 import BASE

VERSIONS = {69:PRIOR,71:BASE}
FIELDS = ("calls","summed_ns","wall_ns","alone_ns","with_copy_ns","with_h2d_ns")


def family(symbol):
    # Demangled signatures distinguish the identical short-kernel grids
    # used by partial 256-token batches from full four-chunk products.
    if "fusion_window::" in symbol:
        return "gate_panel"
    if "RouteGroups<(int)1024>" in symbol:
        if "distribute<" in symbol or "scheduleTails<" in symbol:
            return "route_lists"
        if "matrixExpert<" in symbol and "(int)512," in symbol:
            return "down"
        assert any(k in symbol for k in ("matrixExpert<","routedTile<","stageGate<","activateDown<")),symbol
        return "gate_panel"
    if "zippedPrompt<" in symbol:
        return "q8"
    if "attendTile<" in symbol:
        return "attention"
    if "deltaGroup<" in symbol:
        return "recurrence"
    return "other"


def partition(db,start,end,classify=family,*,by_grid=False):
    names = {}
    totals = defaultdict(Counter)
    points = []
    columns = ",gridX,gridY,gridZ" if by_grid else ""
    query = f"""SELECT start,end,demangledName{columns} FROM CUPTI_ACTIVITY_KIND_KERNEL
                WHERE start>=? AND end<=?"""
    for a,b,key,*grid in db.execute(query,(start,end)):
        signature = (key,*grid)
        if signature not in names:
            name, = db.execute("SELECT value FROM StringIds WHERE id=?",(key,)).fetchone()
            names[signature] = classify(name,*grid)
        tag = names[signature]
        totals[tag].update(calls=1,summed_ns=b-a)
        points.extend(((a,1,tag),(b,-1,tag)))
    for a,b,kind in db.execute("""SELECT start,end,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY
                                  WHERE start>=? AND end<=?""",(start,end)):
        tag = "h2d" if kind==1 else "copy"
        points.extend(((a,1,tag),(b,-1,tag)))
    for a,b in db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET
                              WHERE start>=? AND end<=?""",(start,end)):
        points.extend(((a,1,"copy"),(b,-1,"copy")))
    points.append((end,0,"copy"))
    active = Counter()
    kernels = copies = h2d = 0
    prev = start
    for t,delta,tag in sorted(points):
        if t>prev:
            duration = t-prev
            if kernels==1:
                category = next(iter(active))
            else:
                category = "concurrent_kernels" if kernels else "no_kernel"
            row = totals[category]
            row["wall_ns"] += duration
            row["with_copy_ns" if copies else "alone_ns"] += duration
            if h2d:
                row["with_h2d_ns"] += duration
        if tag in ("copy","h2d"):
            copies += delta
            if tag=="h2d":
                h2d += delta
        else:
            kernels += delta
            active[tag] += delta
            if not active[tag]:
                del active[tag]
        prev = t
    assert not (kernels or active or copies or h2d)
    return totals


def compute(versions=VERSIONS,classify=family,*,by_grid=False):
    for version,base in versions.items():
        uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
        spans = read(B/f"v{version}-sweeps.csv")
        with closing(sqlite3.connect(uri,uri=True)) as db:
            windows = list(db.execute("""SELECT start,end FROM NVTX_EVENTS
                                        WHERE text='prefill layer sweep' ORDER BY start"""))
            for (start,end),span in zip(windows,spans,strict=True):
                assert end-start==int(span["span_ns"])
                for name,row in sorted(partition(db,start,end,classify,by_grid=by_grid).items()):
                    yield dict(version=version,start_token=span["start_token"],family=name,
                               **{field:row[field] for field in FIELDS})


def check(versions=VERSIONS,report=71):
    records = read(B/f"v{report}-timeline.csv")
    expected = set()
    for version in versions:
        data = [r for r in records if int(r["version"])==version]
        overall = defaultdict(Counter)
        for span in read(B/f"v{version}-sweeps.csv"):
            rows = [r for r in data if r["start_token"]==span["start_token"]]
            assert len(rows)==len({r["family"] for r in rows})
            assert {"no_kernel","gate_panel","down","q8","route_lists"}<={r["family"] for r in rows}
            def total(k,skip_empty=False):
                return sum(int(r[k]) for r in rows if not skip_empty or r["family"]!="no_kernel")
            for r in rows:
                expected.add((version,r["start_token"],r["family"]))
                counters = {k:int(r[k]) for k in FIELDS}
                assert all(v>=0 for v in counters.values())
                assert counters["wall_ns"]==counters["alone_ns"]+counters["with_copy_ns"]
                assert counters["with_h2d_ns"]<=counters["with_copy_ns"]
                if r["family"] not in ("no_kernel","concurrent_kernels"):
                    assert counters["wall_ns"]<=counters["summed_ns"]
                overall[r["family"]].update(counters)
            assert total("wall_ns")==int(span["span_ns"])
            assert total("wall_ns",True)==int(span["busy_ns"])
            assert total("with_h2d_ns",True)==int(span["h2d_overlap_ns"])
            assert total("with_h2d_ns")==int(span["h2d_ns"])
            for k in ("summed_ns","calls"):
                assert total(k)==int(span[k])
        for name,c in sorted(overall.items()):
            print(version,name,c["calls"],*[round(c[k]/1e9,5) for k in FIELDS[1:]])
    assert len(records)==len(expected)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("timeline",list(compute()))
    else:
        assert len(sys.argv)==1
    check()
