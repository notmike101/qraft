"""Verify the binary, clock samples and actual shapes of the scheduling experiment."""
from collections import Counter
from contextlib import redirect_stdout
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

from check49 import B, LIVE, SAVED
from trace_groups import CATS, summarize

TRACE = B / "v49-trace.csv"
CLOCK = B / "v49-clocks.csv"


def capture(name, arm):
    from compare16 import process
    path = Path("profiles") / name
    _, meta = process(arm)
    fingerprint = json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert fingerprint["Hash"].lower() == meta["sha256"]
    args = json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
    assert args == meta["args"][1:]
    assert args[args.index("--vocab")+1] == "24576"
    with redirect_stdout(io.StringIO()):
        summarize(name)
    db = sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        kernels = list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.end-k.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
    finally:
        db.close()
    widths = [y for n, x, y, _ in kernels if n == "candidates" and x == 485]
    assert len(widths) == 4 and set(widths) <= {1, 2, 3, 4, 6, 8}
    assert sum(n == "draftTile" and x == 1536 for n, x, y, _ in kernels) == 4
    calls, ns = Counter(), Counter()
    for n, _, _, duration in kernels:
        category = "Draft" if n.startswith("ampere_s16816gemm_bf16") else CATS.get(n, "Other")
        key = (category, n if n in ("singleGate", "tiledGate", "panelDown", "jointDown", "lookupBank",
                                   "copyPlanes", "coldGate") else "")
        calls[key] += 1
        ns[key] += duration
    return [(arm, " ".join(map(str, widths)), *k, calls[k], elapsed, meta["sha256"])
            for k, elapsed in sorted(ns.items())]


def clocks(label):
    from compare16 import process
    root, meta = process(label)
    with (root / "gpu.csv").open() as f:
        rows = [(datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f"), list(map(float, row[1:])))
                for row in list(csv.reader(f))[1:]]
    # Device-wide samples near process exit. No exact phase attribution.
    with (root / "timings.csv").open() as f:
        elapsed = sum(float(r["visible_ms"]) for r in csv.DictReader(f))
    assert elapsed > 6000 and len(rows) >= 12
    window = [(stamp, r) for stamp, r in rows if r[1] >= 90 and r[0] > 22000][-12:]
    assert len(window) == 12
    assert 0 < (window[-1][0] - window[0][0]).total_seconds()*1000 < elapsed
    part = [r for _, r in window]
    assert {(r[6], r[7]) for r in part} == {(3, 8)}
    return [label, *[round(median(r[i] for r in part), 3) for i in range(6)], meta["sha256"]]


def export():
    traces = capture("v49-normal", "v48-mix") + capture("v49-linear-trace", "v49-linear")
    samples = [clocks(label) for label in SAVED + LIVE]
    with TRACE.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("arm widths category kernel calls summed_ns binary_sha256".split())
        w.writerows(traces)
    with CLOCK.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("label used_mib gpu_pct temperature_c watts sm_mhz memory_mhz binary_sha256".split())
        w.writerows(samples)


def report():
    with TRACE.open() as f:
        rows = list(csv.DictReader(f))
    with CLOCK.open() as f:
        samples = list(csv.DictReader(f))
    with (B / "recordings.json").open() as f:
        ref = json.load(f)
    assert {r["binary_sha256"] for r in rows + samples} == {ref[LIVE[0]]["binary_sha256"]}
    assert [r["label"] for r in samples] == SAVED + LIVE
    assert {r["arm"] for r in rows} == {"v48-mix", "v49-linear"}
    for arm in ("v48-mix", "v49-linear"):
        part = [r for r in rows if r["arm"] == arm]
        pattern, = {r["widths"] for r in part}
        widths = list(map(int, pattern.split()))
        assert len(widths) == 4 and set(widths) <= {1, 2, 3, 4, 6, 8}
        singles = 40 * widths.count(1)
        counts = Counter()
        for r in part:
            assert int(r["summed_ns"]) > 0 and int(r["calls"]) > 0
            counts[r["kernel"]] += int(r["calls"])
        assert counts["lookupBank"] == counts["copyPlanes"] == 160
        assert counts["singleGate"] == counts["jointDown"] == singles
        assert counts["panelDown"] == counts["coldGate"] == counts["tiledGate"] == 160-singles
        print(arm, "widths", widths, "kernel calls", counts.total())
        total = sum(int(r["summed_ns"]) for r in part)
        for category in ("Expert products", "Matrix products", "Draft", "HC"):
            ms = sum(int(r["summed_ns"]) for r in part if r["category"] == category)/1e6
            print(category, round(ms, 3), "ms", round(ms*1e8/total, 2), "%")
    for r in samples:
        print(r["label"], r["sm_mhz"], "MHz", r["watts"], "W", r["temperature_c"], "C")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:]:
        raise SystemExit("use no arguments or export")
    report()
