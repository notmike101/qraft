"""Offline scheduling sensitivity. No future outcomes are exposed to the engine."""
from collections import Counter
import csv
from pathlib import Path

from draws24 import read
from lookup39 import load

CHARGES = {1: 9.9, 2: 12., 3: 14.1, 4: 15.8, 6: 19.8, 8: 23.6}


def choose(p, prices, rate, power):
    width, expected, chance = 1, 1., 1.
    best = 1. - prices[1] * rate
    for w, prob in enumerate(p, 2):
        chance *= prob ** power
        expected += chance
        if w in prices and expected - prices[w] * rate > best:
            width, best = w, expected - prices[w] * rate
    return width


def evaluate(streams, costs, reserve, expected):
    def replay(prices, rate, exponent, check=False):
        times = []
        counts = Counter()
        for stream in streams:
            end = len(stream) - int(len(stream) == reserve)
            pos, total = 0, 0.
            while pos < end:
                _, hit, original, prob = stream[pos]
                w = choose(prob, prices, rate, exponent) if pos + 8 <= reserve else 1
                if check:
                    assert w == original
                pos += min(w, hit + 1)
                counts[w] += 1
                total += costs[w]
            times.append(total)
        if check:
            assert [counts[w] for w in CHARGES] == expected
        return times

    control = replay(CHARGES, .225, 1.5, True)
    print("replayed rounds", sum(expected), "estimated control ms", round(sum(control), 2))
    print("confidence_power rate estimated_pct_saved per_stream_pct_saved")
    for exponent in (1., 1.25, 1.5):
        for rate in (.225, .275, .305351):
            time = replay(costs, rate, exponent)
            print(exponent, rate, round(100 * (1 - sum(time) / sum(control)), 3),
                  *[round(100 * (1 - b / a), 2) for a, b in zip(control, time)])

    # An unattainable reference that knows how many proposals will match.
    # Charge fixed average costs even when a different schedule may change misses.
    ideal = []
    for stream in streams:
        end = len(stream) - int(len(stream) == reserve)
        suffix = [0.] * (end + 1)
        for pos in range(end - 1, -1, -1):
            hit = stream[pos][1]
            candidates = costs if pos + 8 <= reserve else (1,)
            suffix[pos] = min(costs[w] + suffix[min(end, pos + min(w, hit + 1))] for w in candidates)
        ideal.append(suffix[0])
    print("hindsight estimated ms", round(sum(ideal), 2), "pct saved", round(100*(1-sum(ideal)/sum(control)), 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    _, replies, original, costs = load()
    sessions = [[] for _ in replies]
    with Path("results/v39-draw.csv").open() as f:
        for turn, pos, mass, hit, w, *rest in csv.reader(f):
            sample = sessions[int(turn)]
            assert int(pos) == len(sample)
            sample.append((float(mass), int(hit), int(w), tuple(map(float, rest[:7]))))
    assert [len(r) for r in sessions] == [len(r) for r in replies]
    print("fixed prompt v38")
    evaluate(sessions, costs, 512, [106, 69, 58, 86, 79, 147])
    agent, prices = read(True)
    print("historical agent v23")
    evaluate(agent, prices, 1536, [1157, 727, 232, 234, 106, 40])
