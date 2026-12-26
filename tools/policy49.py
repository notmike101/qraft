"""Reprice speculative verification on completed draft audits, strictly offline."""
import csv
from math import sqrt, isclose
from pathlib import Path
import sys

B = Path("benchmarks")
TABLE = B / "v49-replay.csv"
WIDTHS = (1, 2, 3, 4, 6, 8)
OLD = "9.9,12.0,14.1,15.8,19.8,23.6"
LINEAR = "8,9.5,11,12.5,15.5,18.5"
# Prices and the marginal conversion enter the comparison only as a product.
RULES = {"v48": (OLD, 225), "rate": (OLD, 250), "times": (LINEAR, 225), "linear": (LINEAR, 250)}


def choose(confidence, rule):
    raw, rate = RULES[rule]
    cost = dict(zip(WIDTHS, map(float, raw.split(",")), strict=True))
    expected = chance = 1.
    best, width = 1-rate/1000*cost[1], 1
    for i, p in enumerate(confidence, 2):
        chance *= p*sqrt(p)
        expected += chance
        if i in cost:
            value = expected - rate/1000*cost[i]
            if value > best:
                best, width = value, i
    return width


def prices(agent):
    with (B / "v48-session-widths.csv").open() as f:
        label = "agent48-cache-mix" if agent else "v4-v48-live-mix-a"
        rows = [r for r in csv.DictReader(f) if r["label"] == label]
    assert [int(r["width"]) for r in rows] == list(WIDTHS)
    return {int(r["width"]): float(r["total_ms"])/int(r["rounds"]) for r in rows}


def load(agent):
    if agent:
        # Earlier four-turn investigation with its own table and expert cache.
        from draws24 import read
        return read(True)[0]
    from compare16 import signatures, process
    folder, meta = process("v49-draw")
    control, ref = process("v48-mix")
    assert meta["sha256"] == ref["sha256"]
    assert meta["args"][1:] == [*ref["args"][1:], "--audit-draws", "results/v49-draw.csv"]
    markers = ("generated_ids ", "widths_123468 ", "diagnostic_fixture=", "bank_steps=", "kv_misses=")
    assert signatures(folder, markers) == signatures(control, markers)
    assert (folder/"out.txt").read_bytes() == (control/"out.txt").read_bytes()
    samples = [[] for _ in range(6)]
    with Path("results/v49-draw.csv").open() as f:
        for run, pos, mass, hit, width, *cols in csv.reader(f):
            sample = samples[int(run)]
            assert int(pos) == len(sample) and len(cols) == 10
            p = tuple(map(float, cols[:7]))
            assert all(0 <= x <= 1 for x in p) and 0 <= int(hit) <= 7
            sample.append((float(mass), int(hit), int(width), p))
            if int(cols[7]):
                assert int(width) == int(cols[7])
                assert int(cols[8]) == min(int(hit)+1, int(width))
    with (folder/"timings.csv").open() as f:
        assert [len(s) for s in samples] == [int(r["visible"]) for r in csv.DictReader(f)]
    return samples


def simulate(agent):
    samples = load(agent)
    reserve = 1536 if agent else 512
    costs = prices(agent)
    for rule in RULES:
        for turn, s in enumerate(samples):
            counts = dict.fromkeys(WIDTHS, 0)
            pos = 0
            while pos < len(s) - int(len(s) == reserve):
                _, hit, original, p = s[pos]
                width = choose(p, rule) if pos + 8 <= reserve else 1
                if rule == "v48":
                    assert width == original
                counts[width] += 1
                # Match count affects the next anchor only after the width is fixed.
                pos += min(hit+1, width)
            assert pos == len(s) - int(len(s) == reserve)
            ms = sum(counts[w]*costs[w] for w in WIDTHS)
            yield ["agent24" if agent else "fixed", turn, rule, len(s), *counts.values(), f"{ms:.6f}"]


def export():
    results = [r for agent in (False, True) for r in simulate(agent)]
    with TABLE.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "reply", "rule", "tokens", *(f"w{w}" for w in WIDTHS), "estimated_ms"])
        writer.writerows(results)


def report():
    with TABLE.open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 10 * len(RULES)
    print("case rule rounds estimated_ms estimated_savings_pct by_reply_pct")
    for case, turns in (("fixed", 6), ("agent24", 4)):
        costs = prices(case == "agent24")
        for rule in RULES:
            rows = [r for r in data if (r["case"], r["rule"]) == (case, rule)]
            assert [int(r["reply"]) for r in rows] == list(range(turns))
            lengths = [int(r["tokens"]) for r in rows]
            counts = [[int(r[f"w{w}"]) for w in WIDTHS] for r in rows]
            times = [float(r["estimated_ms"]) for r in rows]
            rounds = sum(map(sum, counts))
            for ms, widths, n in zip(times, counts, lengths):
                assert min(widths) >= 0 and 0 < sum(widths) <= n
                assert isclose(ms, sum(c*costs[w] for c, w in zip(widths, WIDTHS)), abs_tol=1e-6)
            if rule == "v48":
                base, tokens = times, lengths
                assert (sum(tokens), rounds) == ((2131, 544) if case == "fixed" else (4515, 2496))
            assert tokens == lengths
            print(case, rule, rounds, round(sum(times), 3), round(100*(1-sum(times)/sum(base)), 3),
                  *(round(100*(1-a/b), 2) for a, b in zip(times, base)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:]:
        raise SystemExit("use no arguments or export")
    report()
