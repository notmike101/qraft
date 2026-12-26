"""Recheck full 150K runs against the original decoding trace and summarize rates."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import sys


def read(folder, name):
    lines = (folder / "log.txt").read_text().splitlines()
    return [x for x in lines if x.startswith(name + " ")]


def summary(root, name):
    folder = root / name
    reference = root / "v2-control"
    meta = json.loads((folder / "identity.json").read_text())
    args = meta["args"]
    assert meta["code"] == 0 and "--bench-load" not in args
    assert hashlib.sha256(Path(args[0]).read_bytes()).hexdigest() == meta["sha256"]
    assert "--sample" in args and "--streams" not in args and "--mtp" not in args
    for key, val in (("--occupied", "150000"), ("--ctx", "150512"), ("--tokens", "512"),
                     ("--runs", "6"), ("--seed", "16"), ("--anchor", "-1")):
        assert args.count(key) == 1 and args[args.index(key)+1] == val
    for key in ("prompt_ids", "generated_ids"):
        assert read(folder, key) == read(reference, key)
    assert (folder / "out.txt").read_bytes() == (reference / "out.txt").read_bytes()
    with (folder / "timings.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and all(r["eos"] == "1" for r in rows)
    assert [int(x["evaluated"]) for x in rows] == [150000, 0, 0, 0, 0, 0]
    assert [int(x["cached"]) for x in rows] == [0, 150000, 150000, 150000, 150000, 150000]
    assert [int(x["seed"]) for x in rows] == list(range(16, 22))
    assert [int(x["visible"]) for x in rows] == [380, 483, 349, 284, 365, 270]
    visible = [list(map(float, line.split()[1:])) for line in read(folder, "visible_ms")]
    assert len(visible) == 6
    rate = [1000 * (len(x)-1) / (x[-1]-x[0]) for x in visible]
    assert all(abs(float(r["gen_tps"]) - v) < .005 for r,v in zip(rows, rate))
    pooled = 1000 * sum(len(x)-1 for x in visible[1:]) / sum(x[-1]-x[0] for x in visible[1:])
    assert sum(len(x)-1 for x in visible[1:]) == 1746
    first = rows[0]
    return dict(run=name, fresh_s=round(float(first["prefill_ms"])/1000, 3),
                prompt_tps=first["prompt_tps"], ttft_s=round(float(first["ttft_ms"])/1000, 3),
                first_tps=round(rate[0], 3), warm_min=round(min(rate[1:]), 3),
                warm_median=round(statistics.median(rate[1:]), 3),
                warm_pooled=round(pooled, 3), warm_max=round(max(rate[1:]), 3),
                first_MB=first.get("MB_per_token", ""),
                first_expert_kv_MB=first.get("combined_MB_per_token",first.get("MB_per_token","")),
                warm_median_expert_kv_MB=statistics.median(float(x.get("combined_MB_per_token",x["MB_per_token"])) for x in rows[1:]) if "MB_per_token" in first else "",
                warm_median_MB=statistics.median(float(x["MB_per_token"]) for x in rows[1:])
                if "MB_per_token" in first else "", above_floor=sum(v >= 150 for v in rate))


if __name__ == "__main__":
    records = [summary(Path("results"), name) for name in sys.argv[1:]]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)