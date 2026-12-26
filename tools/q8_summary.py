"""Compare the two Q8 prefill sweeps and check both tail and regular shapes."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

if not __debug__:
    raise RuntimeError("Enable assertions")


def load(path):
    measurements = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            b, n, m = (int(r[f]) for f in ("batch","n","m"))
            assert int(r["exact"]) == b*m
            row = measurements[r["key"], b, n, m]
            assert int(r["mode"]) not in row
            row[int(r["mode"])] = float(r["us"])
    assert len(measurements) == 18
    for (key, b, n, m), row in measurements.items():
        assert (key, 496-b, n, m) in measurements
        assert set(row) == set(range(8 if m == 260 else 12))
    return measurements


trials = [load(path) for path in sys.argv[1:]]
assert len(trials) >= 2 and all(t.keys() == trials[0].keys() for t in trials)
print("matrix batch cols rows best base_us new_us delta_percent_by_run")
for key in trials[0]:
    times = [t[key] for t in trials]
    # Choose the best average among modes faster than control in every run.
    modes = [i for i in times[0] if all(t[i] <= t[0] for t in times)]
    mode = min(modes, key=lambda i: mean(t[i] for t in times))
    print(*key, mode, round(mean(t[0] for t in times), 2), round(mean(t[mode] for t in times), 2),
          *(round(100*(t[mode]/t[0]-1), 2) for t in times))
