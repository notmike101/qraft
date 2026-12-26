"""Compare completed 150K qualification results with identical generation work."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import mean

if not __debug__:
    raise RuntimeError("Assertions must be enabled")


def pair(tag, compare_expert_traffic=True):
    streams, setup, pre, first = [], [], [], []
    snapshots = []
    seen = set()
    for label in ("a", "b"):
        folder = Path("results") / f"v4-{tag}-{label}"
        meta = json.loads((folder / "identity.json").read_text())
        assert meta["code"] == 0 and "--fresh" in meta["args"] and "--profile" not in meta["args"]
        assert meta["pid"] not in seen
        seen.add(meta["pid"])
        assert hashlib.sha256(Path(meta["args"][0]).read_bytes()).hexdigest() == meta["sha256"]
        log = (folder / "log.txt").read_text().splitlines()
        ids = [line for line in log if line.startswith(("prompt_ids ", "generated_ids ", "widths ", "widths_123468 "))]
        assert len(ids) == 13 and len(ids[0].split()) == 150001
        rows = list(csv.DictReader((folder / "timings.csv").open()))
        assert [int(r["seed"]) for r in rows] == list(range(16, 22))
        assert all(int(r["eos"]) == 1 and int(r["free"]) >= 640 * 2**20 for r in rows)
        assert len([l for l in log if l == "cached=0 evaluated=150000"]) == 1
        assert len([l for l in log if l == "cached=150000 evaluated=0"]) == 5
        snapshots.append((ids, (folder / "out.txt").read_bytes(),
                          [[r[k] for k in ("visible", "rounds", "accepted", "proposals", "rollbacks",
                                           "link_bytes", "kv_link_bytes")] for r in rows]))
        streams.extend(rows)
        setup.append(float(re.search(r"load_ms=([0-9.]+)", next(x for x in log if x.startswith("diagnostic=fresh")))[1])/1000)
        pre.append(float(next(x for x in log if x.startswith("prefill_ms=")).split("=")[1])/1000)
        first.append(float(rows[0]["ttft_ms"])/1000)
    assert snapshots[0] == snapshots[1]
    intervals = sum(int(r["visible"])-1 for r in streams)
    assert intervals == 4250
    visible = sum(float(r["visible_ms"]) for r in streams)/1000
    rounds = sum(int(r["rounds"]) for r in streams)
    verify = sum(float(r["verify_ms"])*int(r["rounds"]) for r in streams)/rounds
    stats = dict(setup_s=mean(setup), prefill_s=mean(pre), prompt_tps=150000/mean(pre),
                 ttft_s=mean(first), setup_to_first_s=mean(setup)+mean(first),
                 pooled_tps=intervals/visible, verify_ms=verify, round_ms=visible*1000/rounds)
    # Always require identical fills within each pair. Only allow traffic to
    # differ between two independently qualified cache policies.
    ids, rendered, work = snapshots[0]
    if not compare_expert_traffic:
        work = [row[:-2] + row[-1:] for row in work]
    return (ids, rendered, work), stats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-policy", action="store_true")
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    ref, base = pair(args.tags[0], not args.cache_policy)
    for tag in args.tags:
        snapshot, stats = pair(tag, not args.cache_policy)
        if snapshot != ref:
            raise ValueError(f"{tag} changes output or verification work")
        print(tag, "identical prompt, visible IDs, bytes, widths, counts and",
              "KV fill bytes" if args.cache_policy else "requested fill bytes")
        for k, v in stats.items():
            print(f"  {k} {v:.4f}  {100*(v/base[k]-1):+.3f}%")
