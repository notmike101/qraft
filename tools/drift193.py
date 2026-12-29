"""Which kernels affected by the rejected single-module build run in real reviews?"""
from bisect import bisect_right
from collections import Counter
from contextlib import closing
import sqlite3
import sys

from opening58 import B, read
from session192 import VERSIONS
from tiles94 import save

PHASES = ["sweep", *(f"width_{i}" for i in (1,2,3,4,6,8)), "outside"]


def windows(db, version):
    spans = []
    for label, table, duration in (("prefill layer sweep","sweeps","span_ns"),
                                   ("target verify","targets","target_ns")):
        ranges = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start",(label,))
        for (start,end),row in zip(ranges,read(B/f"v{version}-{table}.csv"),strict=True):
            assert end-start==int(row[duration])
            phase = "sweep" if table=="sweeps" else "width_"+row["width"]
            assert phase in PHASES
            spans.append((start,end,phase))
    spans.sort()
    assert len(spans)==2432 and all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
    return spans


def export():
    symbols = [r["symbol"] for r in read(B/"v192-compile.csv")]
    for version,base in VERSIONS.items():
        uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            spans = windows(db,version)
            starts = [s[0] for s in spans]
            calls, times = Counter(), Counter()
            # Keep all matching IDs even if the trace interns the same name twice.
            params = ",".join("?" for _ in symbols)
            query = f"""SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                        JOIN StringIds s ON k.mangledName=s.id WHERE s.value IN ({params})"""
            for a,b,symbol in db.execute(query,symbols):
                i = bisect_right(starts,a)-1
                assert b>a and (i+1==len(spans) or b<=starts[i+1])
                phase = "outside"
                if i>=0 and a<spans[i][1]:
                    assert b<=spans[i][1]
                    phase = spans[i][2]
                calls[symbol,phase] += 1
                times[symbol,phase] += b-a
            for symbol in symbols:
                row = dict(version=version,symbol=symbol)
                for key in PHASES:
                    row[key+"_calls"] = calls[symbol,key]
                    row[key+"_ns"] = times[symbol,key]
                yield row


def check():
    rows = read(B/"v193-exposure.csv")
    names = [r["symbol"] for r in read(B/"v192-compile.csv")]
    assert len(set(names))==len(names)==43
    assert [(int(r["version"]),r["symbol"]) for r in rows]==[(v,n) for v in VERSIONS for n in names]
    reference = None
    for version in VERSIONS:
        group = [r for r in rows if int(r["version"])==version]
        counts = [int(r[k+"_calls"]) for r in group for k in PHASES]
        durations = [int(r[k+"_ns"]) for r in group for k in PHASES]
        assert all((n==t==0) or (t>=n>0) for n,t in zip(counts,durations,strict=True))
        assert reference is None or counts==reference
        reference = counts
        active = [r for r in group if any(int(r[k+"_calls"]) for k in PHASES)]
        assert len(active)==9
        assert sum(counts)==89458
        assert [sum(int(r[k+"_calls"]) for r in group) for k in PHASES]==[
            7510,18880,32004,8676,5148,4896,2736,9608]
        sweep, = [r for r in active if int(r["sweep_calls"])]
        assert sweep["symbol"].startswith("_Z10indexPanelILi16ELi2ELi2ELi0ELi1E")
        assert sum(int(r["sweep_ns"]) for r in group) <= sum(
            int(r["summed_ns"]) for r in read(B/f"v{version}-sweeps.csv"))
        print(version, len(active),"active kernels,",sum(counts),"calls")
        for k in PHASES:
            print(k,sum(int(r[k+"_calls"]) for r in group),
                  round(sum(int(r[k+"_ns"]) for r in group)/1e9,6),"summed seconds")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires both complete Systems traces.")
    if sys.argv[1:]:
        save(193,"exposure",list(export()))
    check()
