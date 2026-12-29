"""Separate mixer time from overlapping kernels and transfers on the two review traces."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

from byte187 import BINARY, launches
from opening58 import B, read
from strip73 import identity
from tiles94 import save
from timeline71 import compute

STAGES = ("normalize","injectPacked","downActivated","upCombined")
VERSIONS = (147,179)


def family(name):
    return next((s for s in STAGES if f"packed_norm::{s}" in name),"other")


def measured():
    path = Path("profiles/v187-timeline")
    identity(path,BINARY)
    with closing(sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        query = """SELECT s.value,k.start,k.end,k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k
                   JOIN StringIds s ON k.shortName=s.id ORDER BY k.start"""
        stream = previous = None
        for (a,i,name),(op,start,end,s) in zip(launches(),db.execute(query),strict=True):
            assert op==name and (stream is None or stream==s)
            yield dict(arm=a,index=i,kernel=op,ns=end-start,gap_ns=0 if i==0 else start-previous)
            previous,stream = end,s


def check():
    for (a,i,name),r in zip(launches(),read(B/"v187-systems.csv"),strict=True):
        assert (a,i,name)==(int(r["arm"]),int(r["index"]),r["kernel"])
        assert int(r["ns"])>0 and (int(r["gap_ns"])>=0 if i else int(r["gap_ns"])==0)
    rows = read(B/"v187-review.csv")
    assert len(rows)==len(STAGES)*len(VERSIONS)*3
    for v in VERSIONS:
        shapes = read(B/f"v{v}-shapes.csv")
        for stage in STAGES:
            records = [r for r in rows if int(r["version"])==v and r["family"]==stage]
            for sweep,r in zip(read(B/f"v{v}-sweeps.csv"),records,strict=True):
                assert sweep["start_token"]==r["start_token"]
                prior, = [p for p in shapes if p["kernel"]==stage and p["start_token"]==r["start_token"]]
                assert prior["calls"]==r["calls"] and prior["elapsed_ns"]==r["summed_ns"]
                assert int(r["calls"])==int(sweep["chunks"])*(40 if stage in STAGES[:2] else 80)
                assert int(r["summed_ns"])>=int(r["wall_ns"])==int(r["alone_ns"])+int(r["with_copy_ns"])
                assert 0<=int(r["with_h2d_ns"])<=int(r["with_copy_ns"])
            print(v,stage,"summed / alone / with transfer s",
                  *(round(sum(int(r[k]) for r in records)/1e9,6) for k in ("summed_ns","alone_ns","with_copy_ns")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires the private Systems traces.")
    if sys.argv[1:]:
        save(187,"systems",list(measured()))
        files = {v:Path(f"profiles/v{v}-session") for v in VERSIONS}
        save(187,"review",[r for r in compute(files,family) if r["family"] in STAGES])
    check()
