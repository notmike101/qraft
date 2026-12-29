"""Audit parallel prompt taps and isolate recurrent work on the frozen review."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys

from isa105 import BINARY, NATIVE, save
from opening58 import B, digest, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import session85
import session89
import session99
from sweep76 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials89 import PAIRS

SOURCE = session99.SOURCE
BASE = Path("profiles/v105-session")
EXE = Path("build/v4-v105-session.exe")
VERSIONS = {89:session89.BASE,105:BASE}
HISTORY = 8192*3*4


def options():
    args = session99.options()[:-4]
    args[args.index("--quad-index")] = "--prompt-taps"
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if symbol.startswith("void convolution<(int)1>"):
        return "conv1"
    if symbol.startswith(("void prepareJournal(","prepareJournal(")):
        return "prompt_taps"
    if symbol.startswith("void prepare(") or symbol.startswith("prepare("):
        return "prepare"
    if symbol.startswith("void gated<"):
        return "gated"
    return session99.classify(symbol,x,y,z)


def spans(v,db,a,b,token,classifier=classify):
    # Include the history snapshot before the fused kernel. Match the full
    # sequence without summing overlapping nodes or charging unrelated gaps.
    kinds = ("conv1","prepare","recurrence","gated") if v==89 else ("snapshot","prompt_taps","recurrence","gated")
    events = [(l,r,"snapshot") for l,r in db.execute("""
        SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=? AND copyKind=8 AND bytes=?
    """,(a,b,HISTORY))]
    names = {}
    for l,r,key,x,y,z in db.execute("""
        SELECT start,end,demangledName,gridX,gridY,gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE start>=? AND end<=?
    """,(a,b)):
        sig = key,x,y,z
        if sig not in names:
            symbol, = db.execute("SELECT value FROM StringIds WHERE id=?",(key,)).fetchone()
            names[sig] = classifier(symbol,x,y,z)
        if names[sig] in kinds:
            events.append((l,r,names[sig]))
    sequence = sorted(events)
    assert len(sequence)%4==0
    for i in range(0,len(sequence),4):
        group = sequence[i:i+4]
        assert tuple(t for l,r,t in group)==kinds,group
        yield dict(version=v,start_token=token,ordinal=i//4,joined_ns=group[-1][1]-group[0][0],
                   **{f"stage{k}_ns":r-l for k,(l,r,t) in enumerate(group)})


def joined(versions=VERSIONS,classifier=classify):
    for v,base in versions.items():
        with closing(sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
            windows = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start")
            for (a,b),r in zip(windows,read(B/f"v{v}-sweeps.csv"),strict=True):
                assert b-a==int(r["span_ns"])
                yield from spans(v,db,a,b,int(r["start_token"]),classifier)


def export():
    log = audit_session(SOURCE,PAIRS,session89.BASE.with_suffix(".csv"),session89.BASE.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    save("periods",list(shapes(BASE,session85.SHAPES)))
    save("products",list(products(BASE,105)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("joined",list(joined()))


def check():
    check_trace(105,89,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True)
    check_intervals(VERSIONS,105,89)


def check_intervals(versions,version,previous):
    timeline71.check(versions,version)
    data = read(B/f"v{version}-timeline.csv")
    intervals = iter(read(B/f"v{version}-joined.csv"))
    expected = read(B/f"v{previous}-sweeps.csv")
    for v in versions:
        totals = Counter()
        kinds = ("conv1","prepare","recurrence","gated") if v==89 else ("snapshot","prompt_taps","recurrence","gated")
        for span,prior in zip(read(B/f"v{v}-sweeps.csv"),expected,strict=True):
            assert all(span[k]==prior[k] for k in ("chunks","start_token","h2d_bytes","h2d_copies"))
            count = 30*int(span["chunks"])
            added = count if v!=89 and previous==89 else 0
            assert int(span["d2d_bytes"])-int(prior["d2d_bytes"])==HISTORY*added
            assert int(span["d2d_copies"])-int(prior["d2d_copies"])==added
            rows = {r["family"]:r for r in data if int(r["version"])==v and r["start_token"]==span["start_token"]}
            assert ("prompt_taps" in rows)==(v!=89) and ("conv1" in rows)==(v==89)
            sums = Counter()
            for j in range(count):
                r = next(intervals)
                assert (int(r["version"]),r["start_token"],int(r["ordinal"]))==(v,span["start_token"],j)
                assert all(int(x)>0 for k,x in r.items() if k.endswith("_ns"))
                sums.update({k:int(x) for k,x in r.items() if k.endswith("_ns")})
            for i,tag in enumerate(kinds):
                if tag!="snapshot":
                    assert int(rows[tag]["calls"])==count
                    assert sums[f"stage{i}_ns"]==int(rows[tag]["summed_ns"])
            totals.update(sums)
        print(v,kinds,{k:round(t/1e9,6) for k,t in totals.items()})
    assert next(intervals,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        idle()
        validate(SOURCE,True,True,PAIRS)
        record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE,flush_ms=50)
    elif sys.argv[1:]==["export"]:
        export()
        check()
    else:
        assert len(sys.argv)==1
        check()
