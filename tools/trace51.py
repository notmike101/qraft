"""Measure the projection-to-recurrence interval, including graph copies and gaps."""
from collections import Counter
import csv
from pathlib import Path
import sqlite3
import sys

from check51 import B
from trace49 import capture

OUT = B / "v51-trace.csv"
WIDTHS = (3, 8, 4, 1)


def extract(arm):
    name = arm + "-nsys"
    rows = capture(name, arm)
    sha = rows[0][-1]
    direct = arm == "v51-journal"
    db = sqlite3.connect(Path("profiles", name + ".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        kernels = list(db.execute("""SELECT start,end,s.value,k.gridY,k.graphId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY start"""))
        copies = list(db.execute("""SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=8 ORDER BY start"""))
    finally:
        db.close()
    assert tuple(k[3] for k in kernels if k[2] == "candidates") == WIDTHS
    assert len(copies) == (41 if direct else 221)
    replay, = {k[4] for k in kernels if k[2] == "pool"}
    rec = [k for k in kernels if k[4] == replay]
    counts = Counter(k[2] for k in rec)
    assert counts == dict(bankDelta=30, pool=10, convolution=1 if direct else 31,
                          **({"prepareJournal": 30} if direct else {"prepare": 30}))
    for k in ("prepareJournal", "prepare"):
        if counts[k]:
            assert {r[3] for r in rec if r[2] == k} == {1}
    for width, cand in zip(WIDTHS, (k for k in kernels if k[2] == "candidates"), strict=True):
        part = [k for k in kernels if k[4] == cand[4]]
        assert part[0][2] == "expand" and part[-1] == cand
        interval = busy = copy = size = count = n = 0
        ops = ["prepareOne"] if width == 1 else ["prepareJournal"] if direct else ["convolution", "prepare"]
        for i, k in enumerate(part):
            if k[2] != "bankDelta":
                continue
            n += 1
            a = i - len(ops)
            assert part[a-1][2] == ("gdnInput" if width == 1 else "jointPanel")
            assert [p[2] for p in part[a:i]] == ops and part[i-1][3] == width
            start, end = part[a-1][1], k[0]
            # Boundaries are the preceding matrix completion and the start of recurrence.
            # CUPTI can report a copy beginning a few ticks before the
            # previous kernel ends. Use its midpoint only to assign the copy.
            transfers = [(z-y, b) for y,z,b in copies if 2*start <= y+z < 2*end]
            assert len(transfers) == (0 if direct or width == 1 else 2)
            copy += sum(d for d,b in transfers)
            size += sum(b for d,b in transfers)
            count += len(transfers)
            interval += end - start
            busy += sum(p[1]-p[0] for p in part[a:i])
        assert n == 30
        yield dict(arm=arm, width=width, layers=n, copies=count, reported_copy_bytes=size,
                   logical_copy_bytes=0 if not count else n*width*4*(12288+64),
                   copy_ns=copy, prepare_ns=busy, interval_ns=interval,
                   total_d2d=len(copies), total_d2d_bytes=sum(c[2] for c in copies),
                   replay_kernels=len(rec), replay_span_ns=rec[-1][1]-rec[0][0], sha256=sha)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        data = [r for tag in ("v51-base", "v51-journal") for r in extract(tag)]
        with OUT.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and len({r["sha256"] for r in rows}) == 1
    for w, old, new in zip(WIDTHS, rows[:4], rows[4:], strict=True):
        assert int(old["width"]) == int(new["width"]) == w
        assert int(old["copies"]) == (60 if w > 1 else 0) and int(new["copies"]) == 0
        assert int(old["total_d2d"]) - int(new["total_d2d"]) == 180
        assert int(old["logical_copy_bytes"]) == (0 if w == 1 else 30*w*4*(12288+64))
        values = [int(r["interval_ns"]) / 1000 for r in (old, new)]
        print(w, "interval us", *values, "saved", round(values[0]-values[1], 3))
