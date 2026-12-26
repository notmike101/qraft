"""Compare down projections on matched 150K routes and all active output bytes."""
from statistics import median
from pathlib import Path
import csv
import sys

from gate45 import export, read_samples

B = Path("benchmarks")
LAYERS = {13: 16, 14: 24}
WIDTHS = {2: 69, 3: 80, 4: 61, 6: 80, 8: 158}


def check_schedule():
    with (B / "v53-fixed-widths.csv").open() as f:
        rows = list(csv.DictReader(f))
    for tag in "ab":
        parts = [r for r in rows if r["label"] == "v4-v53-live-both-" + tag]
        assert {int(r["width"]): int(r["rounds"]) for r in parts} == {1: 70, **WIDTHS}


def report(kind, rebuild):
    path = B / f"v54-{kind}.csv"
    if rebuild:
        template = "results/v54-" + kind + "-{}.log"
        hashes = [Path(template.format(t) + ".sha256").read_text().strip() for t in "ab"]
        assert len(set(hashes)) == 1 and len(hashes[0]) == 64
        export(template, path, LAYERS, 2 * len(WIDTHS))
    samples = read_samples(path, WIDTHS, LAYERS)
    med = {k: median(v.values()) for k,v in samples.items()}
    # One time per width and format. Keep runs separate and weight both
    # offsets equally. Total times omit scalar rounds, which use jointDown.
    for q in LAYERS:
        for tag in "ab":
            def cost(arm):
                return sum(n * med[tag, o, b, q, arm] for b, n in WIDTHS.items()
                           for o in (24, 96)) / (2 * sum(WIDTHS.values()))
            print(tag, q, "us per layer by arm", *[round(cost(i), 3) for i in range(14)])
            print("change %", *[round(100 * (cost(i)/cost(0) - 1), 2) for i in range(1, 14)])
        for width in WIDTHS:
            keys = [(t, o, width, q) for t in "ab" for o in (24, 96)]
            def saving(i):
                return [100 * (1 - med[key+(i,)] / med[key+(0,)]) for key in keys]
            best = max(range(1, 14), key=lambda i: min(saving(i)))
            print("width", width, "best minimum saving arm", best, *[round(v,2) for v in saving(best)])
    return med


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use Python assertions and no arguments or export")
    check_schedule()
    for kind in ("packed", "lean"):
        print(kind)
        report(kind, bool(sys.argv[1:]))
