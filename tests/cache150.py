"""Check expert placement and every per-stream fill count against independent route replay."""
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from expert13 import P, load, prefill, capacities, simulate

if not __debug__:
    raise RuntimeError("Enable assertions")


def check(name, trace, sizes, prior, prefix):
    folder = P / name
    log = (folder / "log.txt").read_text()
    args = json.loads((folder / "identity.json").read_text())["args"]
    assert "--fresh" in args and "--profile" not in args and "--audit-experts" not in args
    assert log.count("cached=0 evaluated=150000") == 1
    assert log.count("cached=150000 evaluated=0") == 5
    def arg(key):
        return args[args.index(key) + 1] if key in args else "0"
    def number(pattern):
        return int(re.search(pattern, log)[1])
    keep, lazy = int(arg("--expert-keep")), int(arg("--expert-defer"))
    mix = float(arg("--expert-prefix"))
    ranks = (prior + prefix * mix) / (1 + mix)
    host = number(r"host_layers=(\d+)")
    allocated = number(r"bank_init slots=\d+ bytes=(\d+)")
    budget = allocated + number(r"ranked_banks min=\d+ max=\d+ remaining=(\d+)")
    cap = capacities(ranks, sizes, budget)
    assert cap @ sizes == allocated
    resident = cap.copy()
    resident[:host] = (resident[:host] - lazy).clip(min=keep)
    upload = number(r"relocate .* host=(\d+)")
    assert resident[:host] @ sizes[:host] == upload
    if keep or lazy or mix:
        assert number(r"expert_cache keep=(\d+)") == keep
        assert number(r"expert_cache .* loaded=(\d+)") == resident.sum()
        assert number(r"expert_cache .* capacity=(\d+)") == cap.sum()
        assert number(r"expert_cache .* deferred_bytes=(\d+)") == (cap - resident) @ sizes
    rows = list(csv.DictReader((folder / "timings.csv").open()))
    faults = simulate(trace, cap, ranks, protect=keep, lazy=lazy, host=host)
    assert list(faults.sum(1)) == [int(r["misses"]) for r in rows]
    assert list(faults @ sizes) == [int(r["link_bytes"]) for r in rows]
    unique = sum((s > 0).sum() for s in trace)
    demand = faults @ sizes
    print(name, "slots", int(cap.sum()), "initially loaded", int(resident.sum()),
          "misses", faults.sum(1), "total", faults.sum(),
          "coalesced hit %", round(100*(1-faults.sum()/unique), 5))
    print("relocate", upload, "first", demand[0], "warm", demand[1:].sum(),
          "all demand", demand.sum(), "combined", upload + demand.sum())


if __name__ == "__main__":
    trace, _, sizes, _ = load(P / "v13-routes.bin")
    prior, prefix = prefill()
    for name in sys.argv[1:]:
        check(name, trace, sizes, prior, prefix)
