"""Report wall time by kernel family in a four-step Nsight window.

A concurrent interval goes into its own row. Uncovered intervals include
device copies, CPU work, WDDM and profiler effects. Never convert this trace
to a claimed visible token rate.
"""
import collections
import csv
from pathlib import Path
import sqlite3
import sys

families = {
    "Residual mixing": "norm wideDown hcMix hcDown inject injectNorm teamDown mixerDown mixWarp parallelMix",
    "State projections": "gdnInput outputProjection",
    "Recurrent update": "convolution prepare prepareOne delta gated",
    "Expert selection": "routerDot compactDot warpRouter lookupBank poolRoute",
    "KV placement": "resolve fill kvfifo::resolve kvfifo::fill",
    "Cache fills and checks": "fillBank loadPackedBank",
    "Expert execution": "upActivation bankDown jointDown weighted",
    "Input and n-gram": "expand gemv pleGate",
    "Sparse selection": "indexProjection pool prepareIndex indexQuery score scoreGroups scoreTile decodeScores parallelSelect registerSelect tileHistogram tileOffsets filterScores",
    "Sparse attention": "qkvProjection rope attendTile combine",
    "Head and sampling": "packedHead candidates",
}
by_kernel = {k: name for name, names in families.items() for k in names.split()}


def report(stem):
    path = Path("profiles") / (stem + ".sqlite")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    exe = db.execute("select value from META_DATA_CAPTURE where name='PROCESS_0:COMMAND'").fetchone()[0]
    assert exe.replace(chr(92), "/").endswith("build/qwen.exe")
    rows = db.execute(
        "select k.start,k.end,s.value,k.globalPid from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on s.id=k.shortName order by k.start"
    ).fetchall()
    assert rows and len({r[3] for r in rows}) == 1
    steps = sum(kernel == "expand" for _, _, kernel, _ in rows)
    assert steps == 4
    events = []
    for start, end, name, _ in rows:
        events.extend([(start, 1, by_kernel[name]), (end, -1, by_kernel[name])])
    busy = collections.Counter()
    times = collections.Counter()
    last = rows[0][0]
    for t, delta, group in sorted(events):
        category = "Outside kernels" if not busy else "Concurrent families" if len(busy) > 1 else next(iter(busy))
        times[category] += t - last
        busy[group] += delta
        if not busy[group]:
            del busy[group]
        last = t
    span = last - rows[0][0]
    assert not busy and sum(times.values()) == span
    print(stem, len(rows), "kernels", steps, "steps", span / 1e6, "ms")
    with path.with_suffix(".cost.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kernel family", "exclusive ms per step", "percent of window"])
        for family, duration in times.most_common():
            ms = duration / 1e6 / steps
            percent = duration * 100 / span
            writer.writerow([family, round(ms, 6), round(percent, 2)])
            print("%-25s %7.4f ms  %6.2f%%" % (family, ms, percent))


for tag in sys.argv[1:]:
    report(tag)