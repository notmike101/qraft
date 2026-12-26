"""Replay expert-bank traffic under a fixed byte budget on local archives.

Only the calibration prior and the incoming prompt determine capacity.
Recorded routes and previous replies are for scoring and validation only.
"""
import csv
from pathlib import Path
import re
import sys

import numpy as np

from compare16 import process, signatures
from demand21 import read
from expert13 import capacities, load, prefill, simulate


def match(control, current, count):
    a, b = (process(label)[0] for label in (control, current))
    for key in ("generated_ids ", "widths_123468 "):
        assert len(signatures(a, key)) == count and signatures(a, key) == signatures(b, key)
    assert (a / "out.txt").read_bytes() == (b / "out.txt").read_bytes()
    return b


def fixed():
    root = match("v38-audit", "v4-v40-live-tile-a", 6)
    seq, _, sizes, _ = load(Path("results/v38-audit-routes.bin"))
    seed, hist = prefill()
    prior = (seed + .001 * hist) / 1.001
    log = (root / "log.txt").read_text()
    budget = int(re.search(r"bank_init slots=\d+ bytes=(\d+)", log)[1])
    budget += int(re.search(r"ranked_banks min=\d+ max=\d+ remaining=(\d+)", log)[1])
    base = capacities(prior, sizes, budget)
    obs = simulate(seq, base, prior, 96)
    with (root / "timings.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(obs.sum(1)) == [int(x["misses"]) for x in rows]
    assert list(obs @ sizes) == [int(x["link_bytes"]) for x in rows]
    return seq, sizes, prior, budget, 192


def session():
    root = match("agent34-aging", "agent40-cache-tile", 4)
    seq, base, sizes, budget, _, seed, hist = read("agent34-aging")
    prior = (seed + .001 * hist) / 1.001
    assert np.array_equal(capacities(prior, sizes, budget, 160), base)
    rows = simulate(seq, base, prior, 96)
    with (root / "turns.csv").open() as f:
        records = list(csv.DictReader(f))
    # Even entries are known input processing, odd entries are generation.
    total = rows[1::2] + rows[::2]
    assert list(total.sum(1)) == [int(t["misses"]) for t in records]
    assert list(total @ sizes) == [int(t["expert_bytes"]) for t in records]
    return seq, sizes, prior, budget, 160


def screen():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("workload power price slots free_bytes misses first_verify_bytes verify_bytes total_bytes".split())
    for label, task in [("fixed", fixed), ("agent", session)]:
        seq, sizes, prior, budget, floor = task()
        for power in (.125, .25, .5, .75, 1., 1.25, 1.5, 2., 3.):
            adjusted = prior ** power
            adjusted /= adjusted.sum(axis=1)[:, None]
            prices = (1., .5, 0., -.5, -1.) if power == 1 else (1., 0.)
            for price in prices:
                # capacities divides by size once. Set the numerator so
                # the marginal priority is adjusted / bytes**price.
                scores = adjusted * sizes[:, None] ** (1. - price)
                cap = capacities(scores, sizes, budget, floor)
                assert 0 <= budget - cap @ sizes < sizes.max()
                if power == price == 1:
                    assert np.array_equal(cap, capacities(prior, sizes, budget, floor))
                # Initial heat, protection and victim choice stay fixed.
                misses = simulate(seq, cap, prior, 96)
                payload = misses @ sizes
                verify = payload if label == "fixed" else payload[1::2]
                writer.writerow((label, power, price, cap.sum(), budget - cap @ sizes, misses.sum(),
                                 verify[0], verify.sum(), payload.sum()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    screen()
