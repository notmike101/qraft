"""Inspect residual mixing and expert costs in two Nsight Systems captures."""
from collections import Counter
import csv
import io
import json
import sqlite3
import sys
from contextlib import redirect_stdout
from pathlib import Path

from trace_groups import CATS, summarize

FILE = Path("benchmarks/v48-trace.csv")
WIDTHS = {"scalar": [1]*4, "mixed": [3, 8, 4, 1]}
MIX = ("teamDown", "parallelMix", "blockMix", "laneHC")


def capture(mode):
    from compare16 import process
    name = "v48-" + mode
    path = Path("profiles") / name
    _, meta = process("v47-ple")
    fingerprint = json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert fingerprint["Hash"].lower() == meta["sha256"]
    args = json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
    expected = meta["args"][1:]
    if mode == "scalar":
        expected[expected.index("--width-ms")+1] = "9.9,0,1000,0,1000,0"
    assert args == expected and args[args.index("--vocab")+1] == "24576"
    with redirect_stdout(io.StringIO()):
        summarize(name)
    db = sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    kernels = list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.end-k.start
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
    db.close()
    assert [y for n, x, y, _ in kernels if n == "candidates" and x == 485] == WIDTHS[mode]
    assert sum(n == "draftTile" and x == 1536 for n, x, y, _ in kernels) == 4
    calls, times = Counter(), Counter()
    for name, x, y, elapsed in kernels:
        group = "Draft" if name.startswith("ampere_s16816gemm_bf16") else CATS.get(name, "Other")
        key = group, name if name in MIX else "", y if name == "laneHC" else 0
        calls[key] += 1
        times[key] += elapsed
    return [(mode, *key, calls[key], ns, meta["sha256"]) for key, ns in sorted(times.items())]


def report():
    with FILE.open() as f:
        rows = list(csv.DictReader(f))
    with Path("benchmarks/v47-saved.csv").open() as f:
        hashes = {r["executable_sha256"] for r in csv.DictReader(f)}
    assert len(hashes) == 1 and hashes == {r["binary_sha256"] for r in rows}
    assert {r["mode"] for r in rows} == set(WIDTHS)
    for mode, widths in WIDTHS.items():
        groups, calls = Counter(), Counter()
        for r in rows:
            if r["mode"] != mode:
                continue
            name = r["kernel"]
            n, ns = int(r["calls"]), int(r["summed_ns"])
            assert n > 0 and ns > 0
            groups[r["group"]] += ns
            if name:
                assert name in MIX and r["group"] == "HC"
                calls[name, int(r["grid_y"])] += n
                print(mode, name, r["grid_y"], n, round(ns/n/1000, 3), "us/call")
        singles = widths.count(1)
        expected = Counter({("teamDown", 0): 78*singles, ("parallelMix", 0): 78*singles,
                            ("blockMix", 0): 80*(4-singles)})
        for w in widths:
            if w > 1:
                expected["laneHC", w if w < 4 else w//2] += 78
        assert calls == +expected
        print(mode, "summed kernel time")
        for g in ("HC", "Matrix products", "Expert products"):
            print(g, round(groups[g]/1e6, 3), "ms", round(100*groups[g]/sum(groups.values()), 2), "%")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        rows = [r for mode in WIDTHS for r in capture(mode)]
        with FILE.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow("mode group kernel grid_y calls summed_ns binary_sha256".split())
            w.writerows(rows)
    elif sys.argv[1:]:
        raise SystemExit("expected no arguments or export")
    report()
