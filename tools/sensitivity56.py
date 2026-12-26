"""Compare measured batch costs from both configurations before another live trial."""
import csv
import sys

import numpy as np

import prices56 as coarse
from prices56 import B, PRICES, WIDTH, WCOL, index_for, write

TABLE = B / "v56-sensitivity.csv"
TRIAL = B / "v56-pairs.csv"
PAIRS = ("edge3", "fine", "fine2", "edge4")
FINE = "8,9.375,10.625,12.875,15.5,17.75"


def fit(version):
    """Mean ms/round by reply and width, and actual visible time including phase boundaries."""
    costs = np.zeros((6, 6))
    counts = np.zeros_like(costs)
    with (B / f"{version}-seed-widths.csv").open() as f:
        for r in csv.DictReader(f):
            i = int(r["seed"]) - 16
            j = WIDTH == int(r["width"])
            costs[i, j] += float(r["total_ms"])
            counts[i, j] += int(r["rounds"])
    assert (counts > 0).all()
    with (B / "coding150k.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["build"] == version]
    assert [(r["start"], int(r["seed"])) for r in rows] == [(s, k) for s in "AB" for k in range(16, 22)]
    times = np.array([float(r["stream_ms"]) for r in rows]).reshape(2, 6)
    return costs / counts, times.mean(axis=0), counts / 2


def estimate(h):
    projections = []
    for version in ("v55", "v56"):
        prices, observed, counts = fit(version)
        projections.append(observed + ((h - counts) * prices).sum(axis=2))
    # Charge the larger estimate for each reply. Avoid choosing the more favorable calibration.
    ms = np.maximum(*projections)
    _, lengths = coarse.baseline()
    return (1000 * lengths / ms).min(axis=1), 1000 * lengths.sum() / ms.sum(axis=1), ms


def export():
    # Only the offline replay looks at recorded match counts. No server and no GPU work.
    prices = coarse.policies(subdivisions=8)
    assert len(prices) == 217503
    samples = coarse.inputs(False)
    hist = np.concatenate([coarse.screen(prices[i:i+10000], False, samples)[1].astype(np.int16)
                           for i in range(0, len(prices), 10000)])
    minimum, pooled, ms = estimate(hist)
    best = minimum.argmax()
    assert np.all(prices[best] == list(map(float, FINE.split(","))))
    print("tables, above 300, above 301", len(hist), (minimum >= 300).sum(), (minimum >= 301).sum())
    labels = {r: index_for(prices, r) for r in PRICES}
    labels["fine"] = best
    rows = []
    for label, i in labels.items():
        for turn in range(6):
            rows.append(dict(rule=label, seed=16+turn, **dict(zip(WCOL, hist[i, turn])),
                             estimated_ms=f"{ms[i, turn]:.6f}"))
    write(TABLE, rows)


def report():
    with TABLE.open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 30
    h = np.array([[int(r[k]) for k in WCOL] for r in data]).reshape(5, 6, 6)
    assert np.array_equal(h[0], fit("v55")[2]) and np.array_equal(h[1], fit("v56")[2])
    minimum, pooled, ms = estimate(h)
    assert np.allclose(ms.ravel(), [float(r["estimated_ms"]) for r in data], rtol=0, atol=1e-6)
    for i, label in enumerate([*PRICES, "fine"]):
        part = data[i*6:i*6+6]
        assert [r["rule"] for r in part] == [label] * 6
        assert [int(r["seed"]) for r in part] == list(range(16, 22))
        print(label, "estimated floor, pooled, rounds", round(minimum[i], 3),
              round(pooled[i], 3), h[i].sum(axis=1))


def export_pairs():
    from compare16 import process, signatures
    from compare18 import compare
    import hashlib

    labels = ["v56-" + tag for tag in PAIRS]
    compare(labels, draft_rows={tag: 26624 for tag in labels})
    args = process("v56-control")[1]["args"][1:]
    rows = []
    for label in labels:
        root, meta = process(label)
        args[args.index("--width-ms") + 1] = FINE if "fine" in label else PRICES["edge"]
        assert meta["args"][1:] == args and meta["sha256"] == coarse.EXE
        counts = signatures(root, "widths_123468 ")
        ids = signatures(root, "generated_ids ")
        with (root / "timings.csv").open() as f:
            for r, hist, tokens in zip(csv.DictReader(f), counts, ids, strict=True):
                widths = dict(zip(WCOL, hist.split()[1:], strict=True))
                digest = hashlib.sha256(" ".join(tokens.split()[1:]).encode()).hexdigest()
                rows.append(dict(label=label, **r, **widths, output_ids_sha256=digest, executable_sha256=meta["sha256"]))
    write(TRIAL, rows)


def pairs():
    with TRIAL.open() as f:
        rows = list(csv.DictReader(f))
    with TABLE.open() as f:
        predictions = {(r["rule"], r["seed"]): r for r in csv.DictReader(f)}
    with coarse.SAVED.open() as f:
        ref = {r["seed"]: r for r in csv.DictReader(f) if r["label"] == "v56-edge"}
    assert len(rows) == 24 and len(ref) == 6
    # Preserve the forecast. Require the same independently measured differences in both orders.
    observed_deltas = {16: (0, -1, 1, -1, 1, 0), 17: (0, 0, 2, 0, -1, 0)}
    work, trials = {}, {}
    for i, tag in enumerate(PAIRS):
        key = "fine" if "fine" in tag else "edge"
        group = rows[i*6:i*6+6]
        assert [int(r["seed"]) for r in group] == list(range(16, 22))
        for r in group:
            previous = ref[r["seed"]]
            plan = predictions[key, r["seed"]]
            assert r["label"] == "v56-" + tag
            assert r["executable_sha256"] == coarse.EXE and int(r["free"]) >= 640 * 2**20
            assert all(r[k] == previous[k] for k in ("output_ids_sha256", "visible", "eos"))
            delta = tuple(int(r[k]) - int(plan[k]) for k in WCOL)
            forecast_error = observed_deltas.get(int(r["seed"])) if key == "fine" else None
            assert delta == (forecast_error or (0,) * len(WCOL)), (tag, r["seed"], delta)
            counts = np.array([int(r[k]) for k in WCOL])
            assert counts.sum() == int(r["rounds"]) == int(r["visible"]) - int(r["accepted"])
            assert counts @ (WIDTH - 1) == int(r["proposals"])
            assert abs((int(r["visible"]) - 1)*1000/float(r["visible_ms"]) - float(r["gen_tps"])) < 1e-5
        fields = [*WCOL, "rollbacks", "link_bytes", "kv_link_bytes", "misses", "accepted", "free"]
        requests = [[r[k] for k in fields] for r in group]
        assert requests == work.setdefault(key, requests)
        trials.setdefault(key, []).extend(group)
        print(tag, round(2125000/sum(float(r["visible_ms"]) for r in group), 3),
              [round(float(r["gen_tps"]), 3) for r in group])
    for key, group in trials.items():
        print(key, "overall, minimum", round(4250000/sum(float(r["visible_ms"]) for r in group), 3),
              min(float(r["gen_tps"]) for r in group))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions with no arguments or export")
    if sys.argv[1:]:
        export()
        export_pairs()
    report()
    pairs()
