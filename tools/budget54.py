"""Replay every logical QSA page in the recorded batches. No requests enter generation."""
import csv
from pathlib import Path
import re
import struct
import sys
import numpy as np

from compare16 import process, signatures
from expert13 import load, capacities, simulate
from placement54 import B, P, fixed

PREFIX = 37500
CURRENT = 12000
FIRST = 2
PAGE = 8192
GRID = (4096, 6000, 8000, 10000, 11000, 12000, 13000, 14000, 16000, 18000, 20000)
TABLE = B / "v54-budget.csv"


def inputs():
    root, meta = process("v54-pages")
    ref, old = process("v53-both")
    extra = ["--audit-experts", "results/v54-routes.bin", "--audit-pages", "results/v54-pages.bin"]
    assert meta["args"][1:] == old["args"][1:] + extra
    seq, sizes, p, q, budget = fixed()
    prior = (p+.001*q)/1.001
    recent, cap, weights, misses = load(P/"v54-routes.bin")
    assert np.array_equal(weights, sizes)
    assert all(np.array_equal(a, b) for a, b in zip(seq, recent, strict=True))
    assert np.array_equal(simulate(seq, cap, prior, 96), misses)
    for other in [ref] + [P/f"v4-v53-live-both-{t}" for t in "ab"]:
        assert (root/"out.txt").read_bytes() == (other/"out.txt").read_bytes()
        for marker in ("generated_ids ", "widths_123468 ", "kv_misses="):
            assert signatures(root, marker) == signatures(other, marker), marker
    recorded = signatures(root, "kv_misses=")
    assert len(recorded) == 6
    expected = []
    steps = [[] for _ in range(10-FIRST)]
    with (P/"v54-pages.bin").open("rb") as f:
        assert struct.unpack("<6i", f.read(24)) == (0x504B5634, 1, 6, CURRENT, PREFIX, FIRST)
        order = np.fromfile(f, "<i4", (10-FIRST)*PREFIX).reshape(-1, PREFIX)
        assert np.all(np.sort(order, axis=1) == np.arange(PREFIX))
        for run, stream in enumerate(seq):
            widths = stream.sum((1,2)).astype(int)//320
            n, = struct.unpack("<i", f.read(4))
            assert n == sum(widths)
            part = []
            for steps_for_layer in steps:
                part.append(struct.unpack("<i", f.read(4))[0])
                keys = np.fromfile(f, "<u2", n*512).reshape(n, 512)
                assert keys.max() < PREFIX+128
                assert np.all(np.diff(np.sort(keys, axis=1), axis=1) > 0)
                batches = []
                for rows in np.split(keys, np.cumsum(widths)[:-1]):
                    values = rows[rows < PREFIX]
                    # Protect the union of the batch. Repeated keys are
                    # installed by their first occurrence in token order.
                    first = np.unique(values, return_index=True)[1]
                    batches.append(values[np.sort(first)].astype(np.int32))
                steps_for_layer.append(batches)
            assert sum(part) == int(re.search(r"kv_misses=(\d+)", recorded[run])[1])
            expected.append(part)
        assert not f.read(1)
    return order, steps, np.array(expected), seq, prior, sizes, budget


def replay(rank, streams, capacity, *, rounds=False):
    assert 4096 <= capacity < PREFIX
    owner = rank[-capacity:].copy()
    slots = np.full(PREFIX, -1, dtype=np.int32)
    slots[owner] = np.arange(capacity)
    cursor = 0
    used = np.zeros(capacity, dtype=np.int32)
    window = np.arange(4096)
    step = 0
    for stream in streams:
        fills = []
        for keys in stream:
            step += 1
            current = slots[keys]
            missing = keys[current < 0]
            n = len(missing)
            fills.append(n)
            if not n:
                continue
            used[current[current >= 0]] = step
            # At most len(keys)-n slots can be protected, so len(keys)
            # candidates suffice even when every row requests new pages.
            scan = (cursor + window[:len(keys)]) % capacity
            drop = scan[used[scan] != step][:n]
            assert len(drop) == n
            slots[owner[drop]] = -1
            owner[drop] = missing
            slots[missing] = drop
            assert np.all(slots[keys] >= 0)
            cursor = int(drop[-1]+1) % capacity
        yield fills if rounds else sum(fills)


def export():
    order, steps, expected, seq, prior, sizes, budget = inputs()
    rows = []
    for pages in GRID:
        target = budget + (CURRENT-pages) * (10-FIRST) * PAGE
        slots = capacities(prior, sizes, target)
        costs = simulate(seq, slots, prior, 96)
        totals = np.array([list(replay(rank, streams, pages)) for rank, streams
                           in zip(order, steps, strict=True)]).T
        if pages == CURRENT:
            assert np.array_equal(totals, expected)
        for i, (counts, experts) in enumerate(zip(totals, costs, strict=True)):
            rows.append([pages, i+16, int(slots.sum()), target, int(slots @ sizes), int(experts.sum()),
                         int(experts @ sizes), int(counts.sum())*PAGE, *counts])
    with TABLE.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("pages seed slots budget bank_bytes expert_misses expert_bytes kv_bytes".split()
                     + [f"kv_misses_{i}" for i in range(FIRST, 10)])
        out.writerows(rows)


def report():
    with TABLE.open() as f:
        rows = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    with (B/"coding150k.csv").open() as f:
        ref = [r for r in csv.DictReader(f) if r["build"] == "v53"]
    assert len(rows) == 6*len(GRID) and len(ref) == 12
    current = [r for r in rows if r["pages"] == CURRENT]
    for x,y in zip(current*2, ref, strict=True):
        assert x["seed"] == int(y["seed"])
        assert (x["expert_bytes"],x["kv_bytes"]) == (int(y["link_bytes"]),int(y["kv_link_bytes"]))
        assert x["expert_misses"] == int(y["misses"])
    def total(group):
        return sum(r["kv_bytes"]+r["expert_bytes"] for r in group)
    print("pages slots expert_MB KV_MB total_MB delta_MB delta_MB_by_seed")
    for pages in GRID:
        group = [r for r in rows if r["pages"] == pages]
        assert [r["seed"] for r in group] == list(range(16,22))
        assert len({r["slots"] for r in group}) == 1
        for r in group:
            assert r["budget"] == current[0]["budget"] + (CURRENT-pages)*(10-FIRST)*PAGE
            assert 0 <= r["budget"]-r["bank_bytes"] < 2301952
            assert r["kv_bytes"] == PAGE * sum(r[f"kv_misses_{i}"] for i in range(FIRST, 10))
        print(pages, group[0]["slots"], *[round(sum(r[k] for r in group)/1e6, 1)
             for k in ("expert_bytes", "kv_bytes")], round(total(group)/1e6, 1),
             round((total(group)-total(current))/1e6, 1),
             *[round((total([x])-total([y]))/1e6, 1) for x,y in zip(group,current,strict=True)])


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions and no arguments or export")
    if sys.argv[1:]:
        export()
    report()
