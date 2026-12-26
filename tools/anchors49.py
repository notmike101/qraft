"""Compare the offline width forecast against a second audit of the live policy."""
import csv
import sys
from collections import Counter

from policy49 import B, WIDTHS, choose
from check49 import observed, plans

FILE = B / "v49-anchors.csv"


def load(label, control):
    from compare16 import process, signatures
    folder, meta = process(label)
    source, ref = process(control)
    path = f"results/{label}.csv"
    assert meta["sha256"] == ref["sha256"]
    assert meta["args"][1:] == [*ref["args"][1:], "--audit-draws", path]
    fields = ("generated_ids ", "widths_123468 ", "diagnostic_fixture=", "bank_steps=", "kv_misses=")
    assert signatures(folder, fields) == signatures(source, fields)
    assert (folder/"out.txt").read_bytes() == (source/"out.txt").read_bytes()
    replies = [[] for _ in range(6)]
    with open(path) as f:
        for run, pos, mass, hit, width, *cols in csv.reader(f):
            part = replies[int(run)]
            assert int(pos) == len(part) and len(cols) == 10
            p = tuple(map(float, cols[:7]))
            live, keep, checksum = map(int, cols[7:])
            assert 0 <= int(hit) <= 7 and all(0 <= v <= 1 for v in p)
            if live:
                assert live == int(width) and keep == min(live, int(hit)+1)
            part.append((p, int(hit), live, keep, checksum))
    return replies


def replay(seq, rule, check):
    steps = {}
    pos = 0
    while pos < len(seq):
        p, hit, live, keep, _ = seq[pos]
        width = choose(p, rule) if pos+8 <= 512 else 1
        advance = min(width, hit+1)
        if check:
            assert (width, advance) == (live, keep)
        steps[pos] = width, advance
        pos += advance
    assert pos == len(seq)
    if check:
        assert len(steps) == sum(bool(r[2]) for r in seq)
    return steps


def export():
    prior = load("v49-draw", "v48-mix")
    latest = load("v49-policy-draw", "v49-linear")
    actual, expected = observed(), plans()
    rows = []
    for reply, (old, new) in enumerate(zip(prior, latest, strict=True)):
        pairs = list(zip(old, new, strict=True))
        forecast = replay(old, "linear", False)
        live = replay(new, "linear", True)
        for result, key, hist in ((replay(old, "v48", True), "v48", actual),
                                  (live, "linear", actual), (forecast, "linear", expected)):
            totals = Counter(w for w, _ in result.values())
            assert [totals[w] for w in WIDTHS] == hist[key, reply]
        shared = forecast.keys() & live.keys()
        changes = [i for i in shared if forecast[i][0] != live[i][0]]
        decision = ["", "", ""]
        if changes:
            anchor, = changes
            assert forecast[anchor] == (6, 1) and live[anchor] == (4, 1)
            def marginal(seq):
                chance, gain = 1., 0.
                for j, p in enumerate(seq[anchor][0][:5]):
                    chance *= p**1.5
                    if j >= 3:
                        gain += chance
                return gain
            decision = [anchor, marginal(old), marginal(new)]
        rows.append([16+reply, len(pairs), sum(a[4] != b[4] for a, b in pairs),
                     sum(a[0] != b[0] for a, b in pairs), sum(a[1] != b[1] for a, b in pairs),
                     len(forecast), len(live), len(shared),
                     sum(live[i][0] != forecast[i][0] for i in shared),
                     sum(live[i][1] != forecast[i][1] for i in shared), *decision])
    with FILE.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("seed", "tokens", "feature_hash_changes", "confidence_changes", "match_length_changes",
                    "predicted_rounds", "actual_rounds", "shared_anchors", "width_changes", "advance_changes",
                    "changed_anchor", "predicted_gain", "observed_gain"))
        w.writerows(rows)


def report():
    with FILE.open() as f:
        raw = list(csv.DictReader(f))
        detail = ("changed_anchor", "predicted_gain", "observed_gain")
        rows = [{k: int(v) for k, v in r.items() if k not in detail} for r in raw]
    actual, expected = observed(), plans()
    assert len(rows) == 6 and sum(r["tokens"] for r in rows) == 2131
    for i, r in enumerate(rows):
        assert r["seed"] == i+16
        key = "linear", i
        assert r["predicted_rounds"] == sum(expected[key])
        assert r["actual_rounds"] == sum(actual[key])
        assert 0 < r["shared_anchors"] <= min(r["actual_rounds"], r["predicted_rounds"])
        for k in ("feature_hash_changes", "confidence_changes", "match_length_changes"):
            assert 0 <= r[k] <= r["tokens"]
        assert 0 <= r["width_changes"] <= r["shared_anchors"]
        assert 0 <= r["advance_changes"] <= r["shared_anchors"]
        if actual[key] != expected[key]:
            assert r["width_changes"] == 1 and not r["advance_changes"]
            assert 0 <= int(raw[i]["changed_anchor"]) < r["tokens"]
            assert float(raw[i]["predicted_gain"]) > .75 >= float(raw[i]["observed_gain"])
            print("seed", r["seed"], "anchor and marginal gains", *(raw[i][k] for k in detail))
        else:
            assert not any(raw[i][k] for k in detail)
    for k in list(rows[0])[1:]:
        print(k, sum(r[k] for r in rows))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:]:
        raise SystemExit("use no arguments or export")
    report()
