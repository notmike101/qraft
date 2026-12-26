"""Validate matching verification work in the reversed-order 150K diagnostic runs."""
import csv
import hashlib
import json
import re
from pathlib import Path

if not __debug__:
    raise RuntimeError("Validation requires assertions")

reference = None
base_args = None
handlers = {"base": [], "gate": ["--dual-gate"], "lists": ["--dual-gate", "--graph-list"],
            "queued": ["--dual-gate", "--graph-list", "--queue-commit"]}
for tag, extra in handlers.items():
    all_rows = []
    for suffix in ["", "2"]:
        folder = Path("results") / ("v4-v14-" + tag + suffix)
        identity = json.loads((folder/"identity.json").read_text())
        args = identity["args"]
        assert identity["code"] == 0 and not set(args) & {"--profile", "--fresh", "--check-list"}
        assert hashlib.sha256(Path(args[0]).read_bytes()).hexdigest() == identity["sha256"]
        if base_args is None:
            base_args = (identity["sha256"], args[1:])
        assert args[1:] == base_args[1] + extra and identity["sha256"] == base_args[0]
        log = (folder/"log.txt").read_text()
        lines = [line for line in log.splitlines() if line.startswith(
            ("generated_ids ", "widths ", "diagnostic_fixture=read", "expert_cache "))]
        rows = list(csv.DictReader((folder/"timings.csv").open()))
        assert len(rows) == 6 and len(lines) == 14 and all(int(r["eos"]) == 1 for r in rows)
        check = (lines, (folder/"out.txt").read_bytes(),
                 [[r[k] for k in ("seed","visible","rollbacks","rounds","proposals","accepted",
                                   "kv_link_bytes","link_bytes","bank_steps","fallbacks")] for r in rows])
        if reference is None:
            reference = check
        assert check == reference
        all_rows.extend(rows)
    intervals = sum(int(r["visible"])-1 for r in all_rows)
    rounds = sum(int(r["rounds"]) for r in all_rows)
    assert rounds == 1072 and intervals == 4250
    visible = sum(float(r["visible_ms"]) for r in all_rows)
    print(tag, "pooled", round(intervals*1000/visible, 3), "ms/round", round(visible/rounds, 4))
    for phases in (["verify_ms", "sample_ms"], ["draft_ms", "commit_ms"]):
        v = [sum(float(r[k])*int(r["rounds"]) for r in all_rows)/rounds for k in phases]
        print(*phases, *(round(x,4) for x in v), "combined", round(sum(v),4))

log = Path("results/v4-v14-check/log.txt").read_text()
counts = list(map(int, re.findall(r"^verified_candidates=(\d+)", log, re.M)))
assert counts == [int(r["bank_steps"])*1940 for r in all_rows[:6]]
assert [line for line in log.splitlines() if line.startswith(
    ("generated_ids ", "widths ", "diagnostic_fixture=read", "expert_cache "))] == reference[0]
print("bitwise matching (score, ID) pairs", sum(counts))
