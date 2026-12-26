"""Describe cold-cache decay with contiguous windows. Never drop tokens from qualification."""
import csv
from pathlib import Path
import statistics
import sys


def windows(name):
    folder = Path("results") / name
    lines = (folder / "log.txt").read_text().splitlines()
    runs = [list(map(float, s.split()[1:])) for s in lines if s.startswith("visible_ms ")]
    assert len(runs) == 6
    assert [len(r) for r in runs] == [380, 483, 349, 284, 365, 270]
    with (folder / "windows.csv").open("w", newline="") as file:
        out = csv.writer(file)
        out.writerow(["seed", "start_token", "end_token", "intervals", "duration_ms",
                      "visible_per_s", "median_ms", "p95_ms", "max_ms"])
        for i, row in enumerate(runs):
            gaps = [b - a for a, b in zip(row, row[1:])]
            assert all(g > 0 for g in gaps)
            for start in range(0, len(gaps), 64):
                part = gaps[start:start + 64]
                p95 = statistics.quantiles(part, n=20, method="inclusive")[18] if len(part) > 1 else part[0]
                vals = (sum(part), 1000 / statistics.mean(part), statistics.median(part), p95, max(part))
                out.writerow([16+i, start+1, start+1+len(part), len(part), *[round(x, 4) for x in vals]])
            if not i:
                print(name, "first", round(1000 / statistics.mean(gaps), 3),
                      "first 64 gaps", round(1000 / statistics.mean(gaps[:64]), 3),
                      "last 64 gaps", round(1000 / statistics.mean(gaps[-64:]), 3))


for label in sys.argv[1:]:
    windows(label)
