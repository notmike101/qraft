"""Validate full comparisons and summarize the two isolated matrix studies."""
from pathlib import Path
from statistics import median
import re

if not __debug__:
    raise RuntimeError("Enable assertions")

def rows(name):
    for line in Path("results", name).read_text(encoding="utf-8-sig").splitlines():
        yield dict(re.findall(r"(\w+)=([\w.]+)", line))

hc = {}
for r in rows("v10-vectors.txt"):
    width = int(r["width"])
    assert int(r["exact"]) == width * (2*8192+260)
    times = hc.setdefault(width, {})
    mode = int(r["mode"])
    assert mode not in times
    times[mode] = float(r["median_us"])
assert set(hc) == {2, 4, 8}
for width, times in hc.items():
    assert set(times) == set(range(13))
    best = min(range(1, 13), key=times.get)
    print("width", width, "control us", times[0], "best vector mode", best, "us", times[best],
          "change %", round(100*(times[best]/times[0]-1), 2))

cases = {}
for r in rows("v10-batches.txt"):
    key = (int(r["layer"]), r["role"])
    assert int(r["batch"]) == 256 and int(r["exact"]) == 256*8*(2048 if r["role"]=="down" else 512)
    trial = cases.setdefault(key, {}).setdefault(int(r["pass"]), {})
    mode = int(r["packed"])
    assert mode not in trial
    trial[mode] = float(r["us"])
assert set(cases) == {(0, "gate"), (0, "down"), (25, "up")}
for key, trials in cases.items():
    modes = 2 if key == (0, "gate") else 3
    assert list(trials) == list(range(4))
    for k, trial in trials.items():
        assert list(trial) == list(range(modes))[::(-1 if k%2 else 1)]
    for m in range(modes):
        diffs = [t[m]-t[0] for t in trials.values()]
        print(key, "mode", m, "median us", round(median(t[m] for t in trials.values()), 2),
              "median paired change us", round(median(diffs), 2), "faster", sum(d < 0 for d in diffs), "/ 4")
