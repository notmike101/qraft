"""Compare the complete second reply under the original and alternative width prices."""
from collections import Counter
import csv
from pathlib import Path
import re
import sys

from compare16 import process, signatures
from prices56 import B, PRICES, SAVED, WIDTH, WCOL, write
from reply55 import capture, target_rounds

TABLE = B / "v56-reply.csv"
CASES = ["control", "edge", "edge2", "control2"]


def extract(tag):
    rule = tag.removesuffix("2")
    label = "v56-" + rule
    root, ref = process(label)
    args = ref["args"]
    assert args[args.index("--width-ms") + 1] == PRICES[rule]
    counts = list(map(int, signatures(root, "widths_123468 ")[1].split()[1:]))
    path = Path("profiles", f"v56-full17-{tag}")
    log, sha, ranges, calls, kernels = capture(path, label, 26624, sum(counts))
    capacity = int(re.search(r"expert_cache .*?capacity=(\d+)", log)[1])
    assert signatures(root, "widths_123468 ")[0] in log
    assert len(ranges) == sum(counts)
    rows = list(target_rounds(ranges, calls, kernels))
    assert [sum(r["width"] == w for r in rows) for w in WIDTH] == counts
    return [dict(capture=tag, **row, slots=capacity, events=len(kernels), sha256=sha) for row in rows]


def report():
    with SAVED.open() as f:
        saved = {r["label"]: r for r in csv.DictReader(f) if r["seed"] == "17"}
    with TABLE.open() as f:
        data = [{k: v if k in ("capture", "sha256") else int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert len({r["sha256"] for r in data}) == 1
    assert {r["capture"] for r in data} == set(CASES)
    names = [k for k in data[0] if k.endswith("_ns")]
    assert all(0 < r["busy_ns"] <= r["span_ns"] <= r["target_ns"] - r["first_ns"] for r in data)
    assert all(0 <= r["gate_overlap_ns"] <= r["copy_ns"] and r["nodes"] > 0 for r in data)
    assert all(0 < r["launch_ns"] <= r["target_ns"] for r in data)
    sequence = {}
    print("capture rounds slots events", " ".join(n[:-3] for n in names))
    for case in CASES:
        rows = [r for r in data if r["capture"] == case]
        expected = saved["v56-" + case]
        assert [r["step"] for r in rows] == list(range(int(expected["rounds"])))
        widths = [r["width"] for r in rows]
        rule = case.removesuffix("2")
        assert widths == sequence.setdefault(rule, widths)
        counts = Counter(widths)
        assert [counts[w] for w in WIDTH] == [int(expected[k]) for k in WCOL]
        assert len({(r["events"], r["slots"]) for r in rows}) == 1
        assert 0 < sum(r["nodes"] for r in rows) < rows[0]["events"]
        print(case, len(rows), rows[0]["slots"], rows[0]["events"],
              *(round(sum(r[k] for r in rows) / 1e6, 3) for k in names))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions with no arguments or export")
    if sys.argv[1:]:
        write(TABLE, [r for tag in CASES for r in extract(tag)])
    report()
