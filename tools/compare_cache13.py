"""Compare PCIe payload requests and cache timing on matched prefix-hit pilots."""
import csv
import hashlib
import json
from statistics import mean
import re
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable assertions")

reference = None
policies = {}
for name in sys.argv[1:]:
    root = Path("results") / ("v4-" + name)
    meta = json.loads((root / "identity.json").read_text())
    assert meta["code"] == 0 and "--fresh" not in meta["args"] and "--profile" not in meta["args"]
    assert hashlib.sha256(Path(meta["args"][0]).read_bytes()).hexdigest() == meta["sha256"]
    log = (root / "log.txt").read_text().splitlines()
    rows = list(csv.DictReader((root / "timings.csv").open()))
    assert len(rows) == 6 and all(int(r["eos"]) == 1 for r in rows)
    work = ([line for line in log if line.startswith(("diagnostic_fixture=read tokens=150000 checksum=", "generated_ids ", "widths "))],
            (root / "out.txt").read_bytes(),
            [[r[k] for k in ("seed", "visible", "rounds", "accepted", "proposals",
                             "rollbacks", "kv_link_bytes")] for r in rows])
    assert len(work[0]) == 13
    if reference is None:
        reference = work
    assert reference == work
    def fields(tag):
        line = next(line for line in log if line.startswith(tag + " "))
        return dict(re.findall(r"(\w+)=([\d.]+)", line))
    layout = fields("expert_cache")
    host = int(fields("relocate")["host"])
    print(name, "loaded", layout["loaded"], "of", layout["capacity"],
          "deferred", layout["deferred_bytes"], "init ms", fields("bank_init")["ms"],
          "relocation host bytes", host)
    for phase, group in [("first", rows[:1]), ("warm", rows[1:]), ("all", rows)]:
        byte_count = sum(int(r["link_bytes"]) for r in group)
        rate = sum(int(r["visible"])-1 for r in group)*1000 / sum(float(r["visible_ms"]) for r in group)
        print(phase, "misses", sum(int(r["misses"]) for r in group),
              "expert bytes", byte_count, "tok/s", round(rate, 3))
    print("relocation plus expert bytes", host + byte_count)
    key = (meta["sha256"], tuple(meta["args"][1:]))
    sig = (layout, host, [(r["link_bytes"], r["misses"]) for r in rows])
    policies.setdefault(key, []).append((name, sig, float(fields("bank_init")["ms"]), rows))

for trials in policies.values():
    if len(trials) < 2:
        continue
    assert all(v[1] == trials[0][1] for v in trials)
    print("matched", *(v[0] for v in trials), "mean init ms", round(mean(v[2] for v in trials), 3))
    first = [v[3][0] for v in trials]
    print("first mean TTFT ms", round(mean(float(r["ttft_ms"]) for r in first), 3),
          "first mean TTFT plus visible ms",
          round(mean(float(r["ttft_ms"]) + float(r["visible_ms"]) for r in first), 3))
    for phase, indexes in [("first", range(1)), ("warm", range(1, 6)), ("all", range(6))]:
        group = [v[3][i] for v in trials for i in indexes]
        duration = sum(float(r["visible_ms"]) for r in group)
        rate = sum(int(r["visible"])-1 for r in group)*1000 / duration
        print(phase, "pooled tok/s", round(rate, 3), "mean visible ms per process",
              round(duration/len(trials), 3))