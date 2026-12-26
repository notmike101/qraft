"""Associate per-round demand with unprofiled visible stalls. No routing data enters inference."""
import csv
from pathlib import Path
import re
import sys

import numpy as np

from check50 import B, LIVE

TABLE = B / "v50-demand.csv"


def export():
    from compare16 import process, signatures
    from expert13 import capacities, load, prefill, simulate
    from demand21 import farthest
    folder, meta = process("v50-audit")
    control, base = process("v50-both")
    assert meta["sha256"] == base["sha256"]
    assert meta["args"][1:] == [*base["args"][1:], "--audit-experts", "results/v50-routes.bin",
                                 "--audit-draws", "results/v50-draw.csv"]
    assert (folder/"out.txt").read_bytes() == (control/"out.txt").read_bytes()
    seq, saved, sizes, observed = load(Path("results/v50-routes.bin"))
    counts, hist = prefill()
    prior = (counts + .001 * hist) / 1.001
    assert np.array_equal(simulate(seq, saved, prior, 96), observed)
    parts = [[] for _ in seq]
    with Path("results/v50-draw.csv").open() as f:
        for row in csv.reader(f):
            if int(row[12]):
                parts[int(row[0])].append(tuple(int(row[k]) for k in (1, 12, 13)))
    data, comparisons = [], []
    for label in LIVE:
        root, record = process(label)
        assert record["sha256"] == meta["sha256"]
        assert (folder/"out.txt").read_bytes() == (root/"out.txt").read_bytes()
        for marker in ("generated_ids ", "widths_123468 "):
            assert signatures(root, marker) == signatures(folder, marker)
        log = (root/"log.txt").read_text()
        budget = int(re.search(r"bank_init slots=\d+ bytes=(\d+)", log)[1])
        budget += int(re.search(r"ranked_banks min=\d+ max=\d+ remaining=(\d+)", log)[1])
        cap = capacities(prior, sizes, budget)
        assert cap.sum() == 8939
        per = [[] for _ in seq]

        # Any selected expert absent both at startup and throughout the
        # preceding requests must be fetched, for any demand-only policy.
        touched = np.argsort(np.argsort(-prior, axis=1, kind="stable"), axis=1) < cap[:, None]

        def demand(i, w, misses):
            first = ((w > 0) & ~touched).sum(1)
            assert np.all(first <= misses)
            touched[w > 0] = True
            per[i].append((int(misses.sum()), int(misses @ sizes), int(first @ sizes)))

        totals = simulate(seq, cap, prior, 96, observe=demand)
        if label == LIVE[0]:
            # Recorded routes serve only to score offline cache policies.
            # Farthest-next-use is noncausal and never controls a live fill.
            for protect in (96, 16, 0):
                for method in (simulate, farthest):
                    faults = method(seq, cap, prior, protect)
                    for i, row in enumerate(faults):
                        comparisons.append([protect, method.__name__, i+16, int(row.sum()), int(row @ sizes)])
        with (root/"timings.csv").open() as f:
            runs = list(csv.DictReader(f))
        stamps = signatures(root, "visible_ms ")
        for i, (run, s, steps, traffic, lines) in enumerate(zip(runs, seq, parts, per, stamps, strict=True)):
            ticks = [round(10000*float(x)) for x in lines.split()[1:]]
            assert len(ticks) == int(run["visible"])
            assert len(steps) == int(run["rounds"])
            # The audit is a different process. Confirm each inferred burst
            # boundary in the uninstrumented timestamps before attribution.
            anchors = [j for j, (a, b) in enumerate(zip(ticks, ticks[1:])) if b-a > 10000]
            assert anchors == [pos for pos, _, _ in steps], (label, i)
            assert totals[i].sum() == int(run["misses"])
            assert totals[i] @ sizes == int(run["link_bytes"])
            assert sum(w > k for _, w, k in steps) == int(run["rollbacks"])
            pos = previous = 0
            for j, (requests, (offset, width, keep), (misses, payload, first)) in enumerate(
                    zip(s, steps, traffic, strict=True)):
                assert pos == offset and 1 <= keep <= width
                assert (requests.sum(1) == width*8).all()
                # EOS itself has no visible timestamp. Each observed gap
                # includes the previous commit and this draft and target.
                gap = ticks[pos+1]-ticks[pos] if pos+1 < len(ticks) else 0
                data.append([label[-1], i+16, j, width, keep, previous, int((requests > 0).sum()),
                             misses, payload, first, gap])
                previous = keep if keep < width else 0
                pos += keep
            assert pos == len(ticks)
    with TABLE.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("start seed round width keep prior_replay distinct misses expert_bytes compulsory_bytes gap_100ns".split())
        w.writerows(data)
    with (B / "v50-eviction.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("protected policy seed misses expert_bytes".split())
        w.writerows(comparisons)

def report():
    with TABLE.open() as f:
        data = [{k: v if k == "start" else int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    with (B / "v50-pacing.csv").open() as f:
        pacing = list(csv.DictReader(f))
    with (B / "coding150k.csv").open() as f:
        replies = [r for r in csv.DictReader(f) if r["build"] == "v50"]
    assert len(replies) == 12 and len(data) == 1036
    for r in replies:
        part = [d for d in data if d["start"].upper() == r["start"] and d["seed"] == int(r["seed"])]
        assert len(part) == int(r["rounds"])
        assert sum(d["keep"] for d in part) == int(r["visible"])
        assert sum(d["misses"] for d in part) == int(r["misses"])
        assert sum(d["expert_bytes"] for d in part) == int(r["link_bytes"])
        label = LIVE["AB".index(r["start"])]
        stream, = [v for v in pacing if v["label"] == label and int(v["reply"]) == int(r["seed"])-16]
        gaps = [int(g) for g in stream["gaps_100ns"].split()]
        assert [d["gap_100ns"] for d in part] == [x for x in gaps if x > 10000]
        prior = 0
        for j, d in enumerate(part):
            assert j == d["round"] and d["prior_replay"] == prior
            assert 1 <= d["keep"] <= d["width"] and d["width"] in (1, 2, 3, 4, 6, 8)
            assert 320 <= d["distinct"] <= d["width"]*320
            assert 0 <= d["misses"] <= d["distinct"]
            assert 0 <= d["compulsory_bytes"] <= d["expert_bytes"]
            prior = d["keep"] if d["width"] > d["keep"] else 0
            assert (d["gap_100ns"] > 0) == (j+1 < len(part) or d["keep"] > 1)
    a, b = data[:518], data[518:]
    for x, y in zip(a, b, strict=True):
        assert all(x[k] == y[k] for k in x if k not in ("start", "gap_100ns"))
    with (B / "v50-eviction.csv").open() as f:
        policies = list(csv.DictReader(f))
    assert len(policies) == 36
    for locked in (96, 16, 0):
        for policy in ("simulate", "farthest"):
            subset = [r for r in policies if int(r["protected"]) == locked and r["policy"] == policy]
            assert [int(r["seed"]) for r in subset] == list(range(16, 22))
            for r in subset:
                steps = [d for d in a if d["seed"] == int(r["seed"])]
                total = sum(d["expert_bytes"] for d in steps)
                assert int(r["expert_bytes"]) >= sum(d["compulsory_bytes"] for d in steps)
                if policy == "simulate":
                    assert total == int(r["expert_bytes"])
                    assert sum(d["misses"] for d in steps) == int(r["misses"])
            print(locked, policy, "misses", sum(int(r["misses"]) for r in subset),
                  "MB", round(sum(int(r["expert_bytes"]) for r in subset)/1e6, 3))
    for rows in (a, b):
        # Discard the first visit to each width and replay shape in seed 16.
        # Those visits can pay graph creation and first-launch overhead.
        widths, replays, sample = set(), {0}, []
        for d in rows:
            w, prev = d["width"], d["prior_replay"]
            if w in widths and prev in replays and d["gap_100ns"]:
                sample.append(d)
            widths.add(w)
            replays.add(prev)
        print("start", rows[0]["start"], "retained", len(sample), "rounds")
        # Same seed and width. Control for number of distinct routes and
        # previous rollback length. This estimates association, not bus speed.
        groups = sorted({(d["seed"], d["width"]) for d in sample})
        lengths = sorted({d["prior_replay"] for d in sample} - {0})
        design = []
        for d in sample:
            fixed = [(d["seed"], d["width"]) == key for key in groups]
            replay = [d["prior_replay"] == k for k in lengths]
            design.append([*fixed, *replay, d["distinct"]/1000., d["expert_bytes"]/1e6])
        X = np.array(design)
        y = np.array([d["gap_100ns"]/1e4 for d in sample])
        fit, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        assert rank == X.shape[1] and np.isfinite(fit).all()
        slope = fit[-1]
        rmse = np.mean((y-X@fit)**2)**.5
        less = X[:, :-1]
        without = np.linalg.lstsq(less, y, rcond=None)[0]
        print("us per MB", round(1000*slope, 2), "RMSE ms", round(rmse, 4),
              "without bytes", round(np.mean((y-less@without)**2)**.5, 4))
        for seed in (16, 17, 20):
            sub = [d for d in sample if d["seed"] == seed]
            payload = sum(d["expert_bytes"] for d in sub)/1e6
            whole = [d for d in rows if d["seed"] == seed]
            first_mb = sum(d["compulsory_bytes"] for d in whole)/1e6
            total_mb = sum(d["expert_bytes"] for d in whole)/1e6
            print(seed, "total MB", round(total_mb, 2), "initially absent first uses", round(first_mb, 2),
                  "other MB", round(total_mb-first_mb, 2))
            print(seed, "rounds", len(sub), "with misses", sum(d["misses"] > 0 for d in sub),
                  "MB", round(payload, 2), "associated ms", round(payload*slope, 2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:]:
        raise SystemExit("use no arguments or export")
    report()
