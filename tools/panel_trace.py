"""Compare two Nsight Systems captures and measure overlap of GPU fill kernels.

Generate with profile19.ps1 -WidthEight using the same executable. Durations
include empty fill launches and kernel overhead. They cannot measure bus bytes.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys


def active(intervals):
    """Union duration of half-open nanosecond intervals, including nested kernels."""
    elapsed = 0
    cursor = 0
    for start, end in sorted(intervals):
        assert end >= start >= 0
        elapsed += max(0, end - max(start, cursor))
        cursor = max(cursor, end)
    return elapsed


def fill_times(rows):
    groups = {"gate_up": [], "down": [], "kv": [], "other": []}
    for name, start, end, x, y, regs, z in rows:
        if name == "copyPlanes":
            kind = {(8, 2): "gate_up", (16, 1): "down"}[x, z]
        else:
            kind = "kv" if name == "fill" else "other"
        groups[kind].append((start, end))
    assert [len(groups[key]) for key in ("gate_up", "down", "kv")] == [160, 160, 32]
    busy = active([v for events in groups.values() for v in events])
    print("fill calls active_ms concurrent_with_other_kernels_ms alone_ms")
    for key in ("gate_up", "down", "kv", "combined"):
        keys = set(groups) - {"other"} if key == "combined" else {key}
        events = [v for k in keys for v in groups[k]]
        rest = [v for k in set(groups) - keys for v in groups[k]]
        duration = active(events)
        alone = busy - active(rest)
        assert 0 <= alone <= duration
        print(key, len(events), *(f"{v/1e6:.5f}" for v in (duration, duration-alone, alone)))


def compare(before, after):
    prefix = Path("profiles")
    binary = orig = None
    for tag, kernel, flag in [(before, "routerDot", False), (after, "routePanel", True)]:
        identity = json.loads((prefix / (tag + ".hash")).read_text(encoding="utf-8-sig"))
        exe = Path(identity["Path"])
        digest = hashlib.sha256(exe.read_bytes()).hexdigest()
        assert digest == identity["Hash"].lower()
        if binary:
            assert binary == digest
        binary = digest
        args = json.loads((prefix / (tag + ".args")).read_text(encoding="utf-8-sig"))
        for opt in ("--route-panel", "--panel-down"):
            assert args.count(opt) == int(flag)
            if flag:
                args.remove(opt)
        if not flag:
            orig = args
        assert orig == args and "--fresh" not in args
        assert args[args.index("--width-ms")+1] == "1000,0,1000,0,1000,1"
        assert args[args.index("--vocab")+1] == "32768"
        db = sqlite3.connect((prefix / (tag + ".sqlite")).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            cmd = db.execute("select value from META_DATA_CAPTURE where name='PROCESS_0:COMMAND'").fetchone()[0]
            assert exe.name in cmd
            rows = list(db.execute("""select s.value,k.start,k.end,k.gridX,k.gridY,k.registersPerThread,k.gridZ
                from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start"""))
        finally:
            db.close()
        totals = Counter()
        n = Counter()
        for symbol, start, end, *_ in rows:
            totals[symbol] += end-start
            n[symbol] += 1
        assert n["tileHead"] == 4 and all(x[3]*16 == 248320 for x in rows if x[0] == "tileHead")
        down = "panelDown" if flag else "rowDown"
        assert n[kernel] == n[down] == 160
        assert n["routerDot"] + n["routePanel"] == n["rowDown"] + n["panelDown"] == 160
        print(tag, "SHA256", digest)
        print("Saved 150000, forced width eight, four rounds, draft rows 32768, target rows 248320")
        print(len(rows), "kernels, span ms", round((max(r[2] for r in rows)-rows[0][1])*1e-6, 5))
        for symbol in (kernel, down):
            print(symbol, "gridX gridY registersPerThread", sorted({r[3:6] for r in rows if r[0] == symbol}))
        fill_times(rows)
        print("kernel calls summed_ms")
        for k, v in totals.most_common(24):
            print(k, n[k], round(v/1e6, 5))
        print()


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit("Enable assertions and supply the control and candidate trace labels")
    compare(*sys.argv[1:])
