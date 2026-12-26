"""Check coefficient broadcasting on real routed 150K inputs. Timings exclude prefill."""
import csv
from pathlib import Path
from statistics import median
import sys

from gate45 import LAYERS, export, read_samples

FILE = Path("benchmarks/v50-scale.csv")


def report():
    with Path("benchmarks/v49-observed.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["rule"] == "linear"]
    assert [int(r["reply"]) for r in rows] == list(range(6))
    weights = {b: sum(int(r[f"w{b}"]) for r in rows) for b in (4, 6, 8)}
    assert weights == {4: 61, 6: 80, 8: 158}
    summarize(read_samples(FILE), weights)


def summarize(data, weights):
    for q in LAYERS:
        print("format", q, "microseconds per layer, weighted and individual changes in %")
        print("arm     us A     us B     % A     % B ", *(f"  % w{b} " for b in weights), "  wins/12")

        def cost(arm, runs="ab", widths=weights):
            return sum(weights[b] * median(data[tag, offset, b, q, arm].values())
                       for tag in runs for offset in (24, 96) for b in widths) / (
                           len(runs) * 2 * sum(weights[b] for b in widths))

        for arm in range(14):
            def diff(*args):
                return 100 * (cost(arm, *args) / cost(0, *args) - 1)
            wins = sum(median(t.values()) < median(data[k[:-1] + (0,)].values())
                       for k, t in data.items() if k[-2:] == (q, arm))
            values = (cost(arm, "a"), cost(arm, "b"), diff("a"), diff("b"),
                      *(diff("ab", [b]) for b in weights))
            print(f"{arm:3}", *(f"{v:7.2f}" for v in values), f"{wins:6}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    if sys.argv[1:] == ["--export"]:
        export("results/v50-scale-{}.log", FILE)
    elif sys.argv[1:]:
        raise SystemExit("use --export only with local scale replays")
    report()
