"""Verify unchanged target work and audit the changed proposal schedule."""
import csv
import json
import sys

import check46
import check48
from policy49 import B, RULES, TABLE, WIDTHS

BASE = check48.LIVE
LIVE = ["v4-v49-live-linear-" + s for s in "ab"]
SAVED = ["v49-" + s for s in ("base", "linear", "linear2", "base2")]
AGENT = [check48.AGENT[1], "agent48-cache-linear"]


def rule(label):
    return "linear" if label in LIVE + SAVED[1:3] + AGENT[1:] else "v48"


def plans():
    with TABLE.open() as f:
        return {(r["rule"], int(r["reply"])): [int(r[f"w{w}"]) for w in WIDTHS]
                for r in csv.DictReader(f) if r["case"] == "fixed"}


def observed():
    with (B / "v49-observed.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    result = {(r["rule"], int(r["reply"])): [int(r[f"w{w}"]) for w in WIDTHS] for r in rows}
    estimates = plans()
    assert result.keys() == {k for k in estimates if k[0] in ("v48", "linear")}
    # The v48 audit sampled every anchor after the run. A different schedule
    # can publish its hidden history in different groups. Retain both tables.
    diff = {k: [x-y for x, y in zip(hist, estimates[k])] for k, hist in result.items()
            if hist != estimates[k]}
    assert diff == {("linear", 3): [0, 0, 0, 1, -1, 0]}, diff
    return result


def export_observed():
    from compare16 import process, signatures
    actual = {}
    for label in SAVED:
        counts = [list(map(int, s.split()[1:])) for s in signatures(process(label)[0], "widths_123468 ")]
        assert len(counts) == 6
        assert counts == actual.setdefault(rule(label), counts)
    with (B / "v49-observed.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["rule", "reply", *(f"w{i}" for i in WIDTHS)])
        for key, rows in actual.items():
            for i, row in enumerate(rows):
                w.writerow([key, i, *row])


def validate(labels, agent=False):
    from compare16 import process, signatures
    from compare18 import compare
    from check45 import validate_ranks
    validate_ranks()
    compare(labels, agent, draft_rows={k: 24576 for k in labels})
    binary = process(BASE[0])[1]["sha256"]
    measured = observed()
    reference = None
    for label in labels:
        root, meta = process(label)
        assert meta["sha256"] == binary
        args = meta["args"][1:]
        costs, rate = RULES[rule(label)]
        for flag, value in (("--width-ms", costs), ("--marginal-rate", str(rate)),
                            ("--source-ranks", "benchmarks/python314.ids")):
            assert args.count(flag) == 1 and args[args.index(flag)+1] == value
        for flag in ("--adaptive", "--calibrated", "--mix-rows", "--ple-rows", "--rotate-state"):
            assert args.count(flag) == 1
        assert ("--future-kv" in args) == (label not in SAVED)
        assert signatures(root, "mix_rows=") == ["mix_rows=1"]
        assert signatures(root, "source_ranks=") == ["source_ranks=22727"]
        diag, = signatures(root, "diagnostic=")
        assert diag.endswith(" vocab=24576 target_vocab=248320")
        runs = [dict(p.split("=") for p in s.split()) for s in signatures(root, "run=")]
        counts = [list(map(int, s.split()[1:])) for s in signatures(root, "widths_123468 ")]
        assert len(counts) == len(runs)
        for i, (r, hist) in enumerate(zip(runs, counts)):
            assert int(r["rounds"]) == sum(hist)
            if not agent:
                assert hist == measured[rule(label), i], (label, i, hist)
                assert int(r["visible"]) == int(r["rounds"]) + int(r["accepted"])
        if agent:
            report = json.loads((root / "agent.json").read_bytes())
            assert report["input_tokens"] == 192574 and report["source_files"] == 74
            with (root / "turns.csv").open() as f:
                turns = list(csv.DictReader(f))
            assert sum(int(t["visible"]) for t in turns) == 4515
            assert int(turns[-1]["occupied"]) == 199194
            keys = ("turn", "task", "passed", "input", "added", "cached", "occupied", "visible", "eos")
            info = [tuple(t[k] for k in keys) for t in turns]
            if reference is None:
                reference = info
            assert reference == info
    print("Verified the same binary, inputs, sampled outputs and stops with explicit schedule changes")


def saved_report():
    with (B / "v49-saved.csv").open() as f:
        data = list(csv.DictReader(f))
    with (B / "coding150k.csv").open() as f:
        ref = {r["seed"]: r for r in csv.DictReader(f) if r["build"] == "v48" and r["start"] == "A"}
    with (B / "recordings.json").open() as f:
        fingerprint = json.load(f)[BASE[0]]["binary_sha256"]
    expected = observed()
    assert len(data) == 24 and len(ref) == 6
    paired = {}
    print("case pooled_tps minimum_tps rounds proposed accepted draft_ms verify_ms expert_MB kv_MB")
    for label in SAVED:
        rows = [r for r in data if r["label"] == label]
        assert len(rows) == 6
        key = rule(label)
        for i, r in enumerate(rows):
            assert r["executable_sha256"] == fingerprint and int(r["free"]) >= 640 * 2**20
            assert int(r["seed"]) == 16+i and float(r["visible_ms"]) > 0
            assert all(r[k] == ref[r["seed"]][k] for k in ("visible", "output_ids_sha256", "eos"))
            counts = expected[key, i]
            assert sum(counts) == int(r["rounds"]) and int(r["scalar"]) == counts[0]
            assert sum((w-1)*n for w, n in zip(WIDTHS, counts)) == int(r["proposals"])
            assert int(r["rounds"])+int(r["accepted"]) == int(r["visible"])
        fields = check46.FIELDS + ["scalar"]
        work = [tuple(r[k] for k in fields) for r in rows]
        assert work == paired.setdefault(key, work)
        def total(k):
            return sum(int(r[k]) for r in rows)
        def phase(k):
            return sum(float(r[k])*int(r["rounds"]) for r in rows)
        tps = 2125000/sum(float(r["visible_ms"]) for r in rows)
        low = min(1000*(int(r["visible"])-1)/float(r["visible_ms"]) for r in rows)
        print(label, round(tps, 3), round(low, 3), total("rounds"), total("proposals"), total("accepted"),
              *(round(x, 2) for x in (phase("draft_ms"), phase("verify_ms"),
                                      total("link_bytes")/1e6, total("kv_link_bytes")/1e6)))
    for key in ("v48", "linear"):
        elapsed = sum(float(r["visible_ms"]) for r in data if rule(r["label"]) == key)
        print(key, "both orders", round(4250000/elapsed, 4), "tok/s")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    task = sys.argv[1:]
    if task in ([], ["saved"]):
        if task:
            export_observed()
            check46.saved(SAVED, "v49-saved.csv", validate)
        saved_report()
    elif task == ["fixed"]:
        validate(BASE + LIVE)
    elif task == ["agent"]:
        validate(AGENT, True)
    elif task == ["prefill"]:
        from check45 import prefill
        prefill(BASE + LIVE)
    elif task == ["budget"]:
        from budget45 import report
        report(("v48", "mix"), ("v49", "linear"))
    elif task in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if task == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("unknown audit")
