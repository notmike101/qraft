"""Recompute branch projection medians and check Nsight Compute launch identity."""
import csv
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys

from trace54 import COUNTERS

B = Path("benchmarks")
BENCH = B / "v55-branches.csv"
TRACE = B / "v55-counters.csv"
FIELDS = "run width arm sweep outputs us sha256".split()
DIMS = {
    0: ("laneHC<5, 8, 13, 2>", 256),
    3: ("branchPairs<2, 4, 13, 0, 1>", 128),
    7: ("branchPairs<2, 8, 13, 1, 1>", 128),
}


def export():
    digest = sha256(Path("build/branches55/branch_pairs.exe").read_bytes()).hexdigest()
    samples = []
    for run in "ab":
        with Path(f"results/v55-branches-{run}.csv").open() as f:
            for row in csv.reader(f):
                assert len(row) == 5
                samples.append([run, *row, digest])
    events = []
    for arm, (kernel, threads) in DIMS.items():
        base = f"profiles/v55-branches-{arm}-8"
        assert digest == Path(base + ".sha256").read_text().strip()
        with Path(base + "-raw.csv").open(encoding="utf-8-sig") as f:
            units, row = csv.DictReader(f)
        assert units[COUNTERS["duration_ns"]] == "ns" and row["Process Name"] == "branch_pairs.exe"
        assert row["Kernel Name"].startswith(f"void {kernel}(")
        assert row["Grid Size"] == "(65, 4, 1)" and row["Block Size"] == f"({threads}, 1, 1)"
        events.append([arm, threads, digest, *[row[k].replace(",", "") for k in COUNTERS.values()]])
    for out, keys, data in ((BENCH, FIELDS, samples), (TRACE, ["arm", "threads", "sha256", *COUNTERS], events)):
        with out.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(keys)
            writer.writerows(data)


def report():
    with BENCH.open() as f:
        records = list(csv.DictReader(f))
    with TRACE.open() as f:
        profiles = list(csv.DictReader(f))
    assert len(records) == 1872 and len({r["sha256"] for r in records + profiles}) == 1
    assert [(int(r["arm"]), int(r["threads"])) for r in profiles] == [(i, t) for i, (_, t) in DIMS.items()]
    cursor = iter(records)
    print("run width baseline_us best_pair_arm pair_us extra_pct best_alternative_arm extra_pct")
    for name in "ab":
        for width in (2, 3, 4, 6, 8):
            count = 14 if width == 3 else 16
            times = [[] for _ in range(count)]
            for s in range(12):
                for i in range(count):
                    arm = count - 1 - i if s % 2 else i
                    r = next(cursor)
                    assert r["run"] == name and [int(r[k]) for k in FIELDS[1:5]] == [width, arm, s, width*78*260]
                    assert 0 < float(r["us"]) < float("inf")
                    times[arm].append(float(r["us"]))
            med = list(map(median, times))
            pair = min(range(1, 12), key=med.__getitem__)
            other = min(range(1, count), key=med.__getitem__)
            print(name, width, round(med[0], 3), pair, round(med[pair], 3),
                  round(100*(med[pair]/med[0]-1), 2), other, round(100*(med[other]/med[0]-1), 2))
    assert next(cursor, None) is None
    for k in COUNTERS:
        values = [float(r[k]) for r in profiles]
        assert all(0 <= n < float("inf") for n in values)
        print(k, *values)


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions with no arguments or export")
    if sys.argv[1:]:
        export()
    report()
