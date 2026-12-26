"""Verify PLE dispatch in local Nsight traces or inspect the published measurements."""
from collections import Counter
import csv
from pathlib import Path
import sqlite3
import sys

from trace46 import capture
from trace_groups import CATS

FILE = Path("benchmarks/v47-trace.csv")


def trace(arm, symbol, tokens):
    name = arm + "-trace"
    fingerprint = capture(name, arm, 3266560, "bankDelta")
    path = (Path("profiles") / (name + ".sqlite")).resolve()
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    rows = list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.end-k.start,k.streamId
                              FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                              ORDER BY k.start"""))
    db.close()
    streams = {r[4] for r in rows if r[0] == "pleGate"}
    assert len(streams) == 1
    main = [r for r in rows if r[4] in streams]
    gates = [i for i, r in enumerate(main) if r[0] == "pleGate"]
    assert len(gates) == 4
    kind = {}
    for offset, grid, shape in [(2, 2048, "PLE key"), (1, 512, "PLE value")]:
        for index in gates:
            r = main[index-offset]
            assert r[:3] == (symbol, grid, tokens)
            kind[id(r)] = shape
    counts, times = Counter(), Counter()
    for r in rows:
        kernel = r[0]
        category = "Draft" if kernel.startswith("ampere_s16816gemm_bf16") else CATS.get(kernel, "Other")
        if id(r) in kind:
            assert category == "Matrix products"
            category = kind[id(r)]
        counts[category] += 1
        times[category] += r[3]
    return [(arm, category, counts[category], ns, fingerprint) for category, ns in sorted(times.items())]


def export():
    rows = trace("v47-base", "gemv", 8) + trace("v47-ple", "pleRows", 1)
    assert len({r[-1] for r in rows}) == 1
    with FILE.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("label", "category", "calls", "summed_ns", "binary_sha256"))
        w.writerows(rows)


def report():
    with FILE.open() as f:
        data = list(csv.DictReader(f))
    with Path("benchmarks/v47-saved.csv").open() as f:
        binaries = {r["executable_sha256"] for r in csv.DictReader(f)}
    assert len(binaries) == 1 and binaries == {r["binary_sha256"] for r in data}
    assert {r["label"] for r in data} == {"v47-base", "v47-ple"}
    costs = []
    counts = None
    for label in ("v47-base", "v47-ple"):
        rows = [r for r in data if r["label"] == label]
        calls = {r["category"]: int(r["calls"]) for r in rows}
        if counts is None:
            counts = calls
        assert len(calls) == len(rows) and counts == calls and sum(calls.values()) == 4920
        ms = {r["category"]: int(r["summed_ns"])/1e6 for r in rows}
        assert min(ms.values()) > 0 and calls["PLE key"] == calls["PLE value"] == 4
        total = sum(ms.values())
        costs.append((ms["PLE key"] + ms["PLE value"])/4)
        print(label, "mean microseconds per call for key and value",
              *(round(ms[k]*250, 3) for k in ("PLE key", "PLE value")))
        print("summed kernel ms (overlap included)", round(total, 4))
        for k in ("Expert products", "Matrix products", "HC"):
            print(k, round(ms[k], 3), "ms", round(100*ms[k]/total, 2), "%")
    print("combined PLE time reduction %", round(100*(1-costs[1]/costs[0]), 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["--export"]:
        export()
    elif sys.argv[1:]:
        raise SystemExit("run without arguments or use --export with local captures")
    report()
