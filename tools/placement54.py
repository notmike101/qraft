"""Replay expert placement and classify each request by its first use."""
import csv
from pathlib import Path
import re
import sys

import numpy as np

from compare16 import process
from expert13 import capacities, load, prefill, simulate, S
from calibrate54 import inventory, prompt, TASKS

B = Path("benchmarks")
P = Path("results")
TABLE = B / "v54-placement.csv"
LABELS = ["answers", "outline", "report", "answers+outline", "answers+report", "all"]
SOURCES = {
    "outline": "f0ce58e4ffbbc1c1e45ed92e5e01dd06d08a9f6f61eb5a2d715d529d37fa8f39",
    "report": "a9ecd90d944c571cec462ba71049b08c1de723a5b3b5a3c192cad9a6fd544d29",
}


def fixed():
    seq, slots, sizes, seen = load(P / "v50-routes.bin")
    p, q = prefill()
    prior = (p + .001*q) / 1.001
    assert np.array_equal(simulate(seq, slots, prior, 96), seen)
    for tag in "ab":
        folder, _ = process(f"v4-v53-live-both-{tag}")
        log = (folder / "log.txt").read_text()
        used = int(re.search(r"bank_init slots=\d+ bytes=(\d+)", log)[1])
        remaining = int(re.search(r"ranked_banks min=\d+ max=\d+ remaining=(\d+)", log)[1])
        if tag == "a":
            budget = used + remaining
        assert budget == used + remaining
    return seq, sizes, p, q, budget


def counts(task):
    label = "v54-cal-" + task
    folder, meta = process(label)
    assert meta["sha256"] == "8f7655cf7bf21a2f899783486e779675e03ff525cc17ecf418d4e39a809febbb"
    assert (P/(label+"-input.txt")).read_bytes() == prompt(task).encode()
    for flag, value in (("--seed", TASKS[task][0]), ("--runs", 16), ("--tokens", 512)):
        assert meta["args"][meta["args"].index(flag)+1] == str(value)
    src = folder / "routing.bin"
    rows, _, digest = inventory(src)
    assert rows == 8176 and digest == SOURCES[task]
    return np.fromfile(src, np.int32)[3:].reshape(S, 256) / (8.0 * rows)


def split(seq, cap, prior, sizes, keep=96):
    """Separate misses at first use from reuses across the entire six-reply process."""
    rank = np.argsort(np.argsort(-prior, axis=1, kind="stable"), axis=1)
    slots = rank < cap[:, None]
    initial = slots.copy()
    touched = np.zeros_like(slots)
    permanent = rank < keep
    heat = (prior*256).astype(np.float32)
    types = np.zeros((len(seq), 3, S), int)
    rounds = []
    for r, stream in enumerate(seq):
        for w in stream:
            active = w > 0
            heat = (heat.astype(float)*float(np.float32(.999)) + w).astype(np.float32)
            missed = active & ~slots
            misses = missed.sum(1)
            by_kind = np.stack([np.sum(mask, 1) for mask in (
                missed & ~touched & ~initial, missed & ~touched & initial, missed & touched)])
            assert np.array_equal(by_kind.sum(0), misses)
            types[r] += by_kind
            rounds.append((int(misses.sum()), int(misses @ sizes), int(by_kind[0] @ sizes)))
            touched |= active
            for layer in np.flatnonzero(misses):
                victim = slots[layer] & ~active[layer] & ~permanent[layer]
                order = np.where(victim, heat[layer], np.inf)
                drop = np.argsort(order, kind="stable")[:misses[layer]]
                assert np.isfinite(order[drop]).all()
                slots[layer, drop] = False
                slots[layer] |= active[layer]
                assert slots[layer].sum() == cap[layer]
    assert np.array_equal(types.sum(1), simulate(seq, cap, prior, keep))
    return types, rounds


def export():
    seq, sizes, p, q, budget = fixed()
    x, y = counts("outline"), counts("report")
    inputs = [p, x, y, (p+x)/2, (p+y)/2, (p+x+y)/3]
    with (B/"v50-demand.csv").open() as f:
        demand = list(csv.DictReader(f))
    with TABLE.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("prior seed slots bank_bytes absent evicted reused absent_bytes evicted_bytes reused_bytes".split())
        for label, signal in zip(LABELS, inputs, strict=True):
            prior = (signal + .001*q)/1.001
            cap = capacities(prior, sizes, budget)
            types, rounds = split(seq, cap, prior, sizes)
            if label == "answers":
                assert rounds * 2 == [tuple(int(r[k]) for k in ("misses", "expert_bytes", "compulsory_bytes"))
                                      for r in demand]
            for seed, group in enumerate(types, 16):
                out.writerow([label, seed, cap.sum(), cap @ sizes, *group.sum(1), *(group @ sizes)])


def report():
    with TABLE.open() as f:
        rows = list(csv.DictReader(f))
    with (B/"coding150k.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["build"] == "v53"]
    assert len(rows) == 36 and len(refs) == 12
    for label in LABELS:
        group = [r for r in rows if r["prior"] == label]
        assert [int(r["seed"]) for r in group] == list(range(16, 22))
        assert len({(r["slots"], r["bank_bytes"]) for r in group}) == 1
        assert 0 <= 18673296128 - int(group[0]["bank_bytes"]) < 2301952
        data = np.array([[int(r[k]) for k in ("absent", "evicted", "reused",
                                              "absent_bytes", "evicted_bytes", "reused_bytes")]
                         for r in group])
        assert np.all(data >= 0)
        misses = data[:, :3].sum(1)
        traffic = data[:, 3:].sum(1)
        if label == "answers":
            assert list(misses)*2 == [int(r["misses"]) for r in refs]
            assert list(traffic)*2 == [int(r["link_bytes"]) for r in refs]
            print("control by seed: absent, evicted before first use, reused, bytes by class")
            print(data)
        print(label, group[0]["slots"], misses.sum(), traffic.sum(), "seed 17", misses[1], traffic[1])


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions and no arguments or export")
    if sys.argv[1:]:
        export()
    report()
