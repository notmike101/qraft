"""Check packed activations at wide batches and specialization for one to three positions."""
import csv
from pathlib import Path
from statistics import median
import sys

from gate45 import LAYERS, export, read_samples
from gate50 import summarize

B = Path("benchmarks")
FILES = {kind: B / f"v53-{kind}.csv" for kind in ("input", "vector", "short")}


def report(kind):
    with (B / "v52-fixed-widths.csv").open() as f:
        rows = list(csv.DictReader(f))
    weights = {4: 61, 6: 80, 8: 158} if kind != "short" else {1: 70, 2: 69, 3: 80}
    for name in ("a", "b"):
        sub = [r for r in rows if r["label"] == "v4-v52-live-prime-" + name]
        counts = {int(r["width"]): int(r["rounds"]) for r in sub if int(r["width"]) in weights}
        assert counts == weights
    data = read_samples(FILES[kind], weights)
    summarize(data, weights)
    if kind == "short":
        # Chosen from this development screen. Report both offsets and both
        # starts individually before translating layer deltas to the schedule.
        selected = {12: (11, 7, 8), 13: (10, 4, 4)}
        for run in "ab":
            estimated = 0
            for q, arms in selected.items():
                for b, arm in enumerate(arms, 1):
                    pairs = [(median(data[run, o, b, q, 0].values()), median(data[run, o, b, q, arm].values()))
                             for o in (24, 96)]
                    assert all(y < x for x,y in pairs)
                    before, after = (sum(pair)/2 for pair in zip(*pairs))
                    print(run, q, b, arm, round(before, 3), round(after, 3), round(100*(1-after/before), 2))
                    estimated += (before-after)*LAYERS[q]*weights[b]/1000
            print("Projected savings in ms across six replies", round(estimated, 2))
        return
    for q in LAYERS:
        print("format", q, "paired change including pack, us per layer")
        for arm in range(1, 7):
            delta = 0
            for run in "ab":
                for offset in (24, 96):
                    for b, count in weights.items():
                        k = run, offset, b, q
                        delta += count * (median(data[k+(arm+6,)].values()) - median(data[k+(arm,)].values()))
            print(arm, arm+6, round(delta/(4*sum(weights.values())), 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    if sys.argv[1:] and (len(sys.argv) != 3 or sys.argv[1] != "--export" or sys.argv[2] not in FILES):
        raise SystemExit("use --export input, --export vector or --export short only with local gate replays")
    for kind, dest in FILES.items():
        if sys.argv[1:]:
            if sys.argv[2] != kind:
                continue
            export("results/v53-" + kind + "-{}.log", dest)
        print(kind)
        report(kind)
