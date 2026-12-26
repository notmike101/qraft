"""Measure host weight requests when recently touched experts get preference for retention.

The archived routes are for scoring only. No policy, input or expert IDs are
exported to the runtime. The published arithmetic check needs only Python.
"""
import csv
from pathlib import Path
import sys

ROOT = Path("benchmarks")
WINDOWS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
FIELDS = "workload window part rounds misses nonempty_fills first_access_bytes request_bytes".split()


def replay(parts, sizes, cap, prior, window):
    import numpy as np
    from reuse42 import ranks

    order = ranks(prior)
    resident = order < cap[:, None]
    locked = order < 96
    seen = resident.copy()
    assert np.all(cap >= 160)
    last = np.full_like(order, -window-1)
    heat = (256 * prior).astype(np.float32)
    now = 0
    for part in parts:
        misses = np.zeros_like(cap)
        first = np.zeros_like(cap)
        fills = 0
        for request in part:
            now += 1
            active = request > 0
            heat = (heat.astype(float)*float(np.float32(.999)) + request).astype(np.float32)
            count = (active & ~resident).sum(1)
            first += (active & ~seen).sum(1)
            seen |= active
            misses += count
            for layer in np.flatnonzero(count):
                fills += 1
                ok = resident[layer] & ~locked[layer] & ~active[layer]
                pool = np.flatnonzero(ok)
                recent = last[layer, pool] >= now - window
                # Unprotected stale residents go first. Ties use heat, then ID.
                rank = np.lexsort((pool, heat[layer, pool], recent))
                victims = pool[rank[:count[layer]]]
                assert len(victims) == count[layer] and np.all(ok[victims])
                resident[layer, victims] = False
                resident[layer] |= active[layer]
            last[active] = now
        assert np.all(resident[locked]) and np.array_equal(resident.sum(1), cap)
        assert np.all(first <= misses)
        yield len(part), int(misses.sum()), fills, int(first @ sizes), int(misses @ sizes)


def export():
    from capacity41 import fixed, session, match
    from expert13 import capacities

    match("v38-audit", "v4-v43-live-both-a", 6)
    match("agent34-aging", "agent43-cache-both", 4)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(FIELDS)
    for workload, task in (("fixed", fixed), ("agent", session)):
        parts, sizes, prior, budget, floor = task()
        cap = capacities(prior, sizes, budget, floor)
        for window in WINDOWS:
            for index, stats in enumerate(replay(parts, sizes, cap, prior, window)):
                out.writerow((workload, window, index, *stats))


def verify():
    def read(file):
        with (ROOT / file).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    data = read("v43-recent.csv")
    assert len(data) == len(WINDOWS) * 14
    fixed = [r for r in read("coding150k.csv") if r["build"] == "v43" and r["start"] == "A"]
    agent = [r for r in read("sessions.csv") if r["session"] == "agent43-cache-both"]
    assert len(fixed) == 6 and len(agent) == 4
    print("case window misses nonempty_fills first_verify_MB verify_MB known_MB total_MB change_pct")
    for case, runs, n, key in (("fixed", fixed, 1, "link_bytes"), ("agent", agent, 2, "expert_bytes")):
        for window in WINDOWS:
            rows = [{k: int(r[k]) for k in FIELDS[2:]} for r in data
                    if r["workload"] == case and int(r["window"]) == window]
            assert [r["part"] for r in rows] == list(range(n * len(runs)))
            assert all(0 <= r["nonempty_fills"] <= r["misses"] <= 64*r["nonempty_fills"] for r in rows)
            assert all(0 <= r["first_access_bytes"] <= r["request_bytes"] for r in rows)
            if not window:
                control = rows
            for a, b in zip(control, rows, strict=True):
                assert a["first_access_bytes"] == b["first_access_bytes"] and a["rounds"] == b["rounds"]
            for i, live in enumerate(runs):
                part = control[n*i:n*(i+1)]
                assert part[-1]["rounds"] == int(live["rounds"])
                for field, column in (("misses", "misses"), ("request_bytes", key)):
                    assert sum(r[field] for r in part) == int(live[column])
            verify_bytes = sum(r["request_bytes"] for r in rows[n-1::n])
            total = sum(r["request_bytes"] for r in rows)
            change = 100 * (total / sum(int(r[key]) for r in runs) - 1)
            print(case, window, sum(r["misses"] for r in rows), sum(r["nonempty_fills"] for r in rows),
                  *(round(x / 1e6, 3) for x in (rows[n-1]["request_bytes"], verify_bytes, total-verify_bytes, total)),
                  round(change, 3))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("Use recent43.py [export] with assertions on")
    export() if sys.argv[1:] else verify()
