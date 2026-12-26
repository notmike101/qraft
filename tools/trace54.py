"""Check one Q6_K launch per replay against the down projection screen."""
import csv
from pathlib import Path
import sys

from trace53 import METRICS

COUNTERS = {**METRICS, "l2_hit_pct": "lts__t_sector_hit_rate.pct",
            "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed"}
TABLE = Path("benchmarks/v54-counters.csv")


def read(tag, arm, skip, prefix, grid):
    stem = "profiles/v54-" + tag + str(arm) + "-skip" + str(skip)
    with Path(stem + "-raw.csv").open(encoding="utf-8-sig") as f:
        units, row = csv.DictReader(f)
    digest = Path(stem + ".sha256").read_text().strip()
    assert len(digest) == 64 and all(digest == Path(f"results/v54-{tag}-{t}.log.sha256").read_text().strip()
                                     for t in "ab")
    assert units[COUNTERS["duration_ns"]] == "ns" and row["Process Name"] == tag + "_down.exe"
    assert row["Kernel Name"].split(">")[0] == prefix
    assert row["Block Size"] == "(128, 1, 1)" and row["Grid Size"] == grid
    return dict(replay=tag, arm=arm, skip=skip, sha256=digest,
                **{key: row[col].replace(",", "") for key, col in COUNTERS.items()})


def export():
    rows = [read("packed", i, 17, f"void panelDown<14, 5, 14, 4, 1, 4, 2, {i}, 2", "(128, 50, 1)")
            for i in (0, 1)]
    with TABLE.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def report():
    with TABLE.open() as f:
        data = list(csv.DictReader(f))
    assert [(r["replay"], int(r["arm"]), int(r["skip"])) for r in data] == [
        ("packed", 0, 17), ("packed", 1, 17)]
    assert data[0]["sha256"] == data[1]["sha256"]
    for metric in COUNTERS:
        values = [float(r[metric]) for r in data]
        assert all(0 <= v < float("inf") for v in values)
        print(metric, *values)


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use Python assertions and no arguments or export")
    if sys.argv[1:]:
        export()
    report()
