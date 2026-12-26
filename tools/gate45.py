"""Recompute paired warp costs from real 150K gate replays, without a GPU."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

WIDTHS = {4: 86, 6: 79, 8: 147}  # v44, one independent process
LAYERS = {12: 24, 13: 16}
FILE = Path("benchmarks/v45-gates.csv")


def export(path_template="results/v45-pair-{}.log", dest=FILE, counts=LAYERS, shapes=6):
    from gates19 import read

    header = ["run", "offset", "width", "type", "layers", "arm", "pass", "us_per_layer"]
    rows = []
    for tag in "ab":
        path = Path(path_template.format(tag))
        _, layers = read(path, shapes)
        assert layers == counts
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("tiles "):
                values = dict(item.split("=") for item in line.split()[1:])
                rows.append([tag, *(values[k] for k in ("offset", "b", "type", "layers", "arm", "pass", "us"))])
    with dest.open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def read_samples(source=FILE, widths=WIDTHS, counts=LAYERS):
    data = defaultdict(dict)
    with source.open() as f:
        for r in csv.DictReader(f):
            key = (r["run"], int(r["offset"]), int(r["width"]), int(r["type"]), int(r["arm"]))
            i = int(r["pass"])
            assert key[0] in ("a", "b") and key[1] in (24, 96) and key[2] in widths
            assert int(r["layers"]) == counts[key[3]] and 0 <= key[4] <= 13
            assert i not in data[key] and 0 <= i < 8 and 0 < float(r["us_per_layer"]) < 10000
            data[key][i] = float(r["us_per_layer"])
    assert len(data) == 2 * 2 * len(widths) * 2 * 14 and all(len(v) == 8 for v in data.values())
    return data


def report():
    data = read_samples()
    for tag in "ab":
        for q in LAYERS:
            def cost(arm):
                return sum(n * median(data[tag, offset, b, q, arm].values())
                           for b, n in WIDTHS.items() for offset in (24, 96)) / (2 * sum(WIDTHS.values()))

            control = cost(0)
            fastest = min(range(1, 14), key=cost)
            print(tag, q, f"control {control:.3f} us, best pair {fastest} at {cost(fastest):.3f} us",
                  f"({100 * (cost(fastest) / control - 1):+.2f}%), arm 3 {cost(3):.3f} us")
            print("arms 1-13 %", *[round(100 * (cost(i) / control - 1), 2) for i in range(1, 14)])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    if sys.argv[1:] == ["--export"]:
        export()
    elif sys.argv[1:]:
        raise SystemExit("use --export only with local replay logs")
    report()
