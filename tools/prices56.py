"""Replay fixed and historical agent proposal confidence. Only the six prices go to CUDA."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from compare16 import process, signatures
from rows55 import EXE

B = Path("benchmarks")
GRID = B / "v56-prices.csv"
SAVED = B / "v56-saved.csv"
WIDTH = np.array([1, 2, 3, 4, 6, 8])
PRICES = {
    "control": "8,9.5,11,12.5,15.5,18.5",
    "edge": "8,9.25,11.25,13,15.5,17.75",
    "bend": "8,9.25,11.25,13,16,18.75",
    "compact": "8,9.25,10.5,12.25,15.25,18.75",
}
ORDER = "control edge bend compact compact2 bend2 edge2 control2".split()
WCOL = ["w" + str(w) for w in WIDTH]


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def policies(subdivisions=4):
    # Each position's extra price is bounded, including the two-position jumps.
    base = np.array(list(map(float, PRICES["control"].split(","))))
    radius = 3 * subdivisions // 4
    offsets = [(0, *row) for row in itertools.product(range(-radius, radius + 1), repeat=5)]
    prices = base + np.array(offsets) / subdivisions
    slopes = np.diff(prices, axis=1) / np.diff(WIDTH)
    return prices[((slopes >= .75) & (slopes <= 2.25)).all(axis=1)]


def inputs(agent):
    if agent:
        # Older draft and conversation, used only as a sensitivity check.
        from draws24 import read
        samples, _ = read(True)
        samples = [[(hit, p) for _, hit, _, p in s] for s in samples]
        costs = np.zeros((4, 6))
        with (B / "v55-session-widths.csv").open() as f:
            for r in csv.DictReader(f):
                if r["label"] == "agent54-cache-source26":
                    costs[:, WIDTH == int(r["width"])] = float(r["total_ms"]) / int(r["rounds"])
    else:
        root, meta = process("v56-draw")
        control, ref = process("v56-control")
        path = "results/v56-draw.csv"
        assert meta["sha256"] == ref["sha256"] == EXE
        assert meta["args"][1:] == [*ref["args"][1:], "--audit-draws", path]
        keys = ("generated_ids ", "widths_123468 ", "diagnostic_fixture=", "bank_steps=", "kv_misses=")
        assert signatures(root, keys) == signatures(control, keys)
        assert (root / "out.txt").read_bytes() == (control / "out.txt").read_bytes()
        from policy49 import choose
        samples = [[] for _ in range(6)]
        with open(path) as f:
            for turn, pos, mass, hits, width, *cols in csv.reader(f):
                row = samples[int(turn)]
                assert int(pos) == len(row) and len(cols) == 10
                p = tuple(map(float, cols[:7]))
                assert choose(p, "linear") == int(width)
                if int(cols[7]):
                    assert int(cols[7]) == int(width)
                    assert int(cols[8]) == min(int(hits) + 1, int(width))
                row.append((int(hits), p))
        costs = np.zeros((6, 6))
        rounds = np.zeros_like(costs)
        with (B / "v55-seed-widths.csv").open() as f:
            for r in csv.DictReader(f):
                i, w = int(r["seed"]) - 16, WIDTH == int(r["width"])
                costs[i, w] += float(r["total_ms"])
                rounds[i, w] += int(r["rounds"])
        assert (rounds > 0).all()
        costs /= rounds
    assert (costs > 0).all()
    return samples, costs


def screen(prices, agent, observations=None):
    samples, costs = inputs(agent) if observations is None else observations
    hist = np.zeros((len(prices), len(samples), 6), dtype=int)
    reserve = 1536 if agent else 512
    for j, reply in enumerate(samples):
        hits, confidence = zip(*reply)
        p = np.array(confidence)
        hits = np.array(hits)
        assert (p >= 0).all() and (p <= 1).all() and (hits >= 0).all() and (hits <= 7).all()
        # The constant token common to all widths cancels out.
        expected = (p * np.sqrt(p)).cumprod(axis=1).cumsum(axis=1)
        scores = np.column_stack((np.zeros(len(reply)), expected))[:, WIDTH - 1]
        scores[reserve - 7:, 1:] = -np.inf
        end = len(reply) - int(len(reply) == reserve)
        pos = np.zeros(len(prices), dtype=int)
        active = np.arange(len(prices))
        while len(active):
            anchor = pos[active]
            # Causal price decision. Only consult observed matches after selecting the width.
            index = (scores[anchor] - prices[active] * .25).argmax(axis=1)
            hist[active, j, index] += 1
            pos[active] += np.minimum(WIDTH[index], hits[anchor] + 1)
            active = active[pos[active] < end]
        assert (pos == end).all()
    return (hist * costs).sum(axis=2), hist


def index_for(prices, name):
    table = np.array(list(map(float, PRICES[name].split(","))))
    return np.flatnonzero((prices == table).all(axis=1)).item()


def baseline():
    with (B / "coding150k.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["build"] == "v55"]
    assert len(data) == 12
    times = []
    lengths = []
    for seed in range(16, 22):
        a, b = [r for r in data if int(r["seed"]) == seed]
        assert a["visible"] == b["visible"]
        times.append((float(a["stream_ms"]) + float(b["stream_ms"])) / 2)
        lengths.append(int(a["visible"]) - 1)
    return np.array(times), np.array(lengths)


def export_grid():
    prices = policies()
    base = index_for(prices, "control")
    fixed, h = screen(prices, False)
    agent, ah = screen(prices, True)
    times, intervals = baseline()
    # Add the difference in expected work to the two-start average for each seed.
    ms = fixed - fixed[base] + times
    floor = (intervals * 1000 / ms).min(axis=1)
    pooled = 1000 * intervals.sum() / ms.sum(axis=1)
    savings = 100 * (1 - agent.sum(axis=1) / agent[base].sum())
    assert len(prices) == 9947
    assert h[base].sum(axis=1).tolist() == [94, 133, 82, 69, 88, 50]
    rows = []
    for name in PRICES:
        i = index_for(prices, name)
        for j, counts in enumerate([*h[i], *ah[i]]):
            k = j if j < 6 else j - 6
            change = fixed if j < 6 else agent
            rows.append(dict(rule=name, workload="fixed" if j < 6 else "historical", reply=k,
                             **dict(zip(WCOL, counts)), delta_ms=f"{change[i,k]-change[base,k]:.6f}"))
        print(name, round(floor[i], 3), round(pooled[i], 3), round(savings[i], 3))
    print("All schedules", len(prices), "estimated best floor", floor.max(), "best pool", pooled.max())
    write(GRID, rows)


def export_saved():
    from compare18 import compare
    labels = ["v56-" + name for name in ORDER]
    compare(labels, draft_rows={tag: 26624 for tag in labels})
    expected = process("v55-code26")[1]["args"][1:]
    rows = []
    for tag, label in zip(ORDER, labels, strict=True):
        root, meta = process(label)
        arm = tag.removesuffix("2")
        expected[expected.index("--width-ms") + 1] = PRICES[arm]
        assert meta["sha256"] == EXE and meta["args"][1:] == expected
        assert signatures(root, "split_pages=") == ["split_pages=1 slots=96000 bytes=786432000"]
        assert signatures(root, "diagnostic_fixture=") == [
            "diagnostic_fixture=read tokens=150000 checksum=12548704799124801328"]
        counts = signatures(root, "widths_123468 ")
        ids = signatures(root, "generated_ids ")
        with (root / "timings.csv").open() as f:
            for r, hist, tokens in zip(csv.DictReader(f), counts, ids, strict=True):
                widths = dict(zip(WCOL, hist.split()[1:], strict=True))
                fields = ("seed", "visible", "eos", "visible_ms", "rounds", "proposals", "accepted",
                          "rollbacks", "draft_ms", "verify_ms", "misses", "link_bytes", "kv_link_bytes", "free")
                digest = hashlib.sha256(" ".join(tokens.split()[1:]).encode()).hexdigest()
                rows.append(dict(label=label, **{k: r[k] for k in fields}, **widths,
                                 output_ids_sha256=digest, executable_sha256=meta["sha256"]))
    write(SAVED, rows)


def report():
    with GRID.open() as f:
        estimates = list(csv.DictReader(f))
    assert len(estimates) == 40
    times, intervals = baseline()
    with (B / "coding150k.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["build"] == "v55" and r["start"] == "A"]
    with SAVED.open() as f:
        data = list(csv.DictReader(f))
    assert len(refs) == 6 and len(data) == 6 * len(ORDER)
    seen = {}
    samples = {}
    print("arm, predicted minimum and pooled, observed minimum and pooled, rounds, expert MB, KV MB")
    for index, tag in enumerate(ORDER):
        rule = tag.removesuffix("2")
        pred = [r for r in estimates if r["rule"] == rule and r["workload"] == "fixed"]
        offline = [r for r in estimates if r["rule"] == rule and r["workload"] == "historical"]
        assert [int(r["reply"]) for r in offline] == list(range(4))
        assert [int(r["reply"]) for r in pred] == list(range(6))
        rows = data[index * 6:index * 6 + 6]
        for r, ref, estimate in zip(rows, refs, pred, strict=True):
            assert r["label"] == "v56-" + tag and r["executable_sha256"] == EXE
            assert all(r[k] == ref[k] for k in ("visible", "seed", "eos", "output_ids_sha256"))
            assert int(r["free"]) >= 640 * 2**20 and float(r["visible_ms"]) > 0
            assert all(r[k] == estimate[k] for k in WCOL), (tag, r["seed"])
            counts = np.array([int(r[k]) for k in WCOL])
            assert int(r["rounds"]) == counts.sum() == int(r["visible"]) - int(r["accepted"])
            assert int(r["proposals"]) == counts @ (WIDTH - 1)
        keys = ["rollbacks", "misses", "link_bytes", "kv_link_bytes", "free"]
        requests = [[r[k] for k in keys] for r in rows]
        assert requests == seen.setdefault(rule, requests)
        ms = np.array([float(r["visible_ms"]) for r in rows])
        samples.setdefault(rule, []).append(ms)
        forecast = times + [float(r["delta_ms"]) for r in pred]
        def rates(cost):
            return round((intervals * 1000 / cost).min(), 3), round(intervals.sum() * 1000 / cost.sum(), 3)
        print(tag, *rates(forecast), *rates(ms), sum(int(r["rounds"]) for r in rows),
              *(round(sum(int(r[k]) for r in rows) / 1e6, 2) for k in ("link_bytes", "kv_link_bytes")))
    print("Paired results: minimum, median, pooled, count >= 300")
    for rule, pair in samples.items():
        assert len(pair) == 2
        rates = intervals * 1000 / np.array(pair)
        print(rule, rates.min().round(3), np.median(rates).round(3),
              round(4250000 / np.sum(pair), 3), int((rates >= 300).sum()))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("enable assertions and use no arguments or export")
    if sys.argv[1:]:
        export_grid()
        export_saved()
    report()
