"""Offline expert traffic bounds and two time scales for replacement.

Routes only score the policies. They are never written to a serving profile.
Use the historical audits checked by capacity41.py, with NumPy installed.
"""
import csv
import sys

import numpy as np

from capacity41 import fixed, match, session
from demand21 import farthest
from expert13 import capacities, simulate


def ranks(prior):
    return np.argsort(np.argsort(-prior, axis=1, kind="stable"), axis=1)


def replay(parts, cap, prior, agent, weight, decay, known_credit):
    # Long-lived frequency counts uses. The shorter window counts one use
    # per block to avoid treating an eight-position batch as eight reuses.
    rank = ranks(prior)
    resident = rank < cap[:, None]
    locked = rank < 96
    assert np.all(cap >= 96 + 64)
    slow = (256 * prior).astype(np.float32)
    recent = np.zeros_like(slow)
    faults = np.zeros((len(parts), len(cap)), np.int64)
    for i, part in enumerate(parts):
        credit = known_credit if agent and i % 2 == 0 else 1.
        for requests in part:
            active = requests > 0
            # Use double intermediates for a single rounded FP32 update.
            slow = (slow.astype(float)*float(np.float32(.999)) + requests*credit).astype(np.float32)
            if weight:
                recent = (recent.astype(float)*float(np.float32(decay)) + active*credit).astype(np.float32)
            need = (active & ~resident).sum(1)
            faults[i] += need
            for layer in np.flatnonzero(need):
                allowed = resident[layer] & ~locked[layer] & ~active[layer]
                score = slow[layer] + np.float32(weight) * recent[layer]
                order = np.argsort(np.where(allowed, score, np.inf), kind="stable")
                evict = order[:need[layer]]
                assert np.all(allowed[evict])
                resident[layer, evict] = False
                resident[layer] |= active[layer]
        assert np.array_equal(resident.sum(1), cap)
        assert np.all(resident[locked])
    return faults


def experiment(name, task):
    parts, sizes, prior, budget, floor = task()
    agent = name == "agent"
    cap = capacities(prior, sizes, budget, floor)
    observed = simulate(parts, cap, prior, 96)
    # With fixed opening slots, the first access to each absent expert
    # requires a transfer even if replacement can see all future requests.
    touched = ranks(prior) < cap[:, None]
    cold = np.zeros_like(observed)
    for i, part in enumerate(parts):
        wants = part.any(0)
        cold[i] = (wants & ~touched).sum(1)
        touched |= wants
    optimal = farthest(parts, cap, prior, 96)
    assert np.all(cold <= optimal) and np.all(cold <= observed)
    assert np.all(optimal.sum(0) <= observed.sum(0))
    writer = csv.writer(sys.stdout, lineterminator="\n")

    def record(kind, faults, weight="", decay="", credit=""):
        total = faults @ sizes
        gen = total[1::2] if agent else total
        writer.writerow((name, kind, weight, decay, credit, faults.sum(), gen[0], gen.sum(),
                         total.sum()-gen.sum(), total.sum()))

    record("first_access", cold)
    record("future", optimal)
    for weight, decay in [(0, 0)] + [(w, d) for d in (.90, .97, .99) for w in (.5, 2, 8)]:
        for credit in ((1, .25, 0) if agent else (1,)):
            faults = replay(parts, cap, prior, agent, weight, decay, credit)
            if not weight and credit == 1:
                assert np.array_equal(observed, faults)
            assert np.all(faults >= cold)
            assert np.all(faults.sum(0) >= optimal.sum(0))
            record("replay", faults, weight, decay, credit)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    match("v38-audit", "v4-v42-live-qsa-a", 6)
    match("agent34-aging", "agent42-cache-qsa", 4)
    print("workload,policy,recent_weight,recent_decay,known_credit,misses,first_verify_bytes,"
          "verify_bytes,known_bytes,total_bytes")
    experiment("fixed", fixed)
    experiment("agent", session)
