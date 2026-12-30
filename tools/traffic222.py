"""Measure exposed H2D time between the last sweep start and draft restoration."""
from contextlib import closing
from pathlib import Path
import sqlite3
from heapq import merge

from opening58 import union


def bands(version):
    uri = Path(f"profiles/v{version}-session.sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        start,split = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start DESC LIMIT 1").fetchone()
        stop, = db.execute("SELECT min(start) FROM NVTX_EVENTS WHERE text='draft restore'").fetchone()
        assert start<split<=stop
        for phase,a,b in (("sweep",start,split),("after",split,stop)):
            kernels = list(db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=? ORDER BY start",(a,b)))
            copies = list(db.execute("SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=? AND copyKind=1 ORDER BY start",(a,b)))
            # In the old post-sweep segment each layer transfers separate gate, up and down.
            experts = [c for c in copies if c[2]>=128*2**20]
            busy = union(kernels)
            outside = union(merge(kernels,copies))-busy
            yield dict(version=version,phase=phase,span_ns=b-a,calls=len(kernels),busy_ns=busy,
                       copies=len(copies),h2d_bytes=sum(c[2] for c in copies),h2d_outside_ns=outside,
                       h2d_overlap_ns=union(copies)-outside,large_copies=len(experts),
                       large_bytes=sum(c[2] for c in experts),large_outside_ns=union(merge(kernels,experts))-busy)
