"""Locate cross-schedule draft replay errors without making audit data available to inference."""
from collections import Counter
import csv
import math
import sys

from compare16 import process, signatures
from prices56 import B, EXE, PRICES, WIDTH, write
from sensitivity56 import FINE

TABLE = B / "v56-confidence.csv"
RULES = {"control": PRICES["control"], "fine": FINE}


def choose(probs, costs):
    scale = [float(x) * .25 for x in costs.split(",")]
    survivor = 1.
    values = [1.]
    for p in probs:
        survivor *= p * math.sqrt(p)
        values.append(values[-1] + survivor)
    ranked = sorted(((values[w-1] - c, int(w)) for w, c in zip(WIDTH, scale, strict=True)),
                    key=lambda item: -item[0])
    return ranked[0][1], ranked[0][0] - ranked[1][0]


def read_audit(rule):
    base = "v56-" + rule
    name = "v56-draw" if rule == "control" else "v56-fine-draw"
    path = f"results/{name}.csv"
    root, meta = process(name)
    control, ref = process(base)
    assert meta["sha256"] == ref["sha256"] == EXE
    assert meta["args"][1:] == [*ref["args"][1:], "--audit-draws", path]
    assert meta["args"][meta["args"].index("--width-ms")+1] == RULES[rule]
    keys = ("generated_ids ", "widths_123468 ", "diagnostic_fixture=", "bank_steps=", "kv_misses=")
    assert signatures(root, keys) == signatures(control, keys)
    assert (root / "out.txt").read_bytes() == (control / "out.txt").read_bytes()
    assert (root / "out.txt").read_bytes() == (process("v56-control")[0] / "out.txt").read_bytes()
    replies = [[] for _ in range(6)]
    with open(path) as f:
        for run, pos, mass, hit, width, *cols in csv.reader(f):
            reply = replies[int(run)]
            assert int(pos) == len(reply) and len(cols) == 10
            p = tuple(map(float, cols[:7]))
            assert all(0 <= x <= 1 for x in p) and 0 <= int(hit) <= 7
            assert choose(p, RULES[rule])[0] == int(width)
            reply.append((p, int(hit), int(cols[7]), int(cols[8]), cols[9], mass))
    for reply, line in zip(replies, signatures(root, "widths_123468 "), strict=True):
        pos = 0
        counts = Counter()
        while pos < len(reply):
            p, hit, live, keep, *_ = reply[pos]
            assert choose(p, RULES[rule])[0] == live and keep == min(hit+1, live)
            counts[live] += 1
            pos += keep
        assert pos == len(reply) and sum(bool(r[2]) for r in reply) == sum(counts.values())
        assert [counts[w] for w in WIDTH] == list(map(int, line.split()[1:]))
    return replies


def export():
    control = read_audit("control")
    fine = read_audit("fine")
    rows = []
    for seed, (a, b) in enumerate(zip(control, fine, strict=True), 16):
        changed = mismatches = 0
        decisions = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert x[4:] == y[4:], (seed, i)
            changed += x[0] != y[0]
            mismatches += x[1] != y[1]
            if not y[2]:
                continue
            w1, m1 = choose(x[0], FINE)
            w2, m2 = choose(y[0], FINE)
            if w1 != w2:
                decisions.append((i, w1, w2, f"{m1:.9f}", f"{m2:.9f}"))
        rows.append(dict(seed=seed, positions=len(a), confidence_changes=changed, match_changes=mismatches,
                         width_changes=len(decisions), details=" ".join(",".join(map(str, d)) for d in decisions)))
    write(TABLE, rows)


def report():
    with TABLE.open() as f:
        records = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in records] == list(range(16, 22))
    assert sum(int(r["positions"]) for r in records) == 2131
    for r in records:
        changes = r["details"].split()
        assert 0 <= len(changes) == int(r["width_changes"]) <= int(r["confidence_changes"]) <= int(r["positions"])
        assert 0 <= int(r["match_changes"]) <= int(r["positions"])
        for item in changes:
            i, old, new, before, after = item.split(",")
            assert 0 <= int(i) < int(r["positions"])
            assert int(old) in WIDTH and int(new) in WIDTH and old != new
            assert 0 <= float(before) <= 7 and 0 <= float(after) <= 7
            print("seed, position, old and new width and margins", r["seed"], i, old, new, before, after)
    for k in ("confidence_changes", "match_changes", "width_changes"):
        print(k, sum(int(r[k]) for r in records))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions with no arguments or export")
    if sys.argv[1:]:
        export()
    report()
