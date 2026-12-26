"""Relate expert demand to first-reply GPU graphs and unprofiled 150K delivery gaps."""
import csv
import re
from pathlib import Path
import sqlite3
import sys

from check52 import B
from first51 import inspect

OUT = B / "v52-rounds.csv"
WIDTHS = (1, 2, 3, 4, 6, 8)


def demand(raw):
    import numpy as np
    from expert13 import capacities, load, prefill, simulate
    seq, cap, sizes, seen = load(Path("results/v50-routes.bin"))
    p, q = prefill()
    data = []

    def observe(i, w, misses):
        if i == 0:
            data.append((int(w.sum()//320), int(np.count_nonzero(w)), int(misses.sum()), int(misses @ sizes)))

    prior = (p+.001*q)/1.001
    assert np.array_equal(simulate(seq, cap, prior, 96), seen)
    # Profiling reserves extra memory. Reconstruct placement at the recorded
    # capacity rather than reusing the slot count of the unprofiled replay.
    used = int(re.search(r"bank_init slots=\d+ bytes=(\d+)", raw)[1])
    left = int(re.search(r"ranked_banks min=\d+ max=\d+ remaining=(\d+)", raw)[1])
    actual = capacities(prior, sizes, used+left)
    assert actual.sum() == int(re.search(r"expert_cache .* capacity=(\d+)", raw)[1])
    simulate(seq, actual, prior, 96, observe=observe)
    return data


def extract():
    tag = "v52-prime-early-lite"
    schedule, _ = inspect(tag, "v52-prime-early")
    db = sqlite3.connect(Path("profiles", tag + ".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        # A GPU graph may start before the associated CPU launch returns.
        # Match using correlation IDs rather than attempting to order the two.
        launches = list(db.execute("""SELECT r.start,r.end,t.start,t.end,t.graphId
            FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE t JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING(correlationId)
            JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cudaGraphLaunch%' ORDER BY r.start"""))
        nvtx = list(db.execute("""SELECT text,start,end FROM NVTX_EVENTS
            WHERE text IN ('draft','target verify') ORDER BY start"""))
        raw, = db.execute("""SELECT s.value FROM ProcessStreams p JOIN StringIds s ON s.id=p.contentId
            WHERE s.value LIKE '%generated_ids %'""").fetchone()
    finally:
        db.close()
    assert len(nvtx) == 2*len(schedule)
    visits = demand(raw)
    graph_ids, rows, cursor = {}, [], 0
    for k, (row, (width, distinct, misses, size)) in enumerate(zip(schedule, visits, strict=True)):
        assert row[:3] == [0, k, width]
        assert row[3] == row[5] == 1
        draft, target = nvtx[2*k:2*k+2]
        assert draft[0] == "draft" and target[0] == "target verify" and draft[2] <= target[1]
        rec = dict(seed=16, step=k, width=width, distinct=distinct, misses=misses, expert_bytes=size)
        for i, kind, scope in [(5, "draft", draft), (3, "target", target), (9, "rollback", None),
                               (7, "publish", None)]:
            assert row[i] in (0, 1)
            if not row[i]:
                continue
            a, b, x, y, graph = launches[cursor]
            cursor += 1
            assert a < b and x < y and (b-a)/1000 < row[i+1]+4
            if scope is None:
                continue
            assert scope[1] <= a < b <= scope[2]
            key = (kind, width if kind == "target" else 0)
            assert graph_ids.setdefault(key, graph) == graph
            rec[kind + "_range_ns"] = scope[2]-scope[1]
            rec[kind + "_launch_ns"] = b-a
            rec[kind + "_gpu_ns"] = y-x
        rows.append(rec)
    assert len(set(graph_ids.values())) == 7 and cursor == len(launches)
    banks = [dict(t.split("=") for t in s.split()) for s in raw.splitlines() if s.startswith("bank_steps=")]
    bank, = banks
    assert sum(r["misses"] for r in rows) == int(bank["misses"])
    assert sum(r["expert_bytes"] for r in rows) == int(bank["link_bytes"])
    return rows


def report(part):
    import numpy as np
    assert [r["step"] for r in part] == list(range(94))
    assert all(r["seed"] == 16 for r in part)
    assert sum(r["expert_bytes"] for r in part) == 847511552
    assert sum(r["misses"] for r in part) == 404
    print("Seed 16 draft range/GPU and target range/GPU ms")
    print(*(round(sum(r[k] for r in part)/1e6, 3) for k in
            ("draft_range_ns", "draft_gpu_ns", "target_range_ns", "target_gpu_ns")))
    # Control for width and how often different rows select different experts.
    a = np.array([[*(int(r["width"] == w) for w in WIDTHS), r["distinct"]/1000,
                   r["expert_bytes"]/1e6] for r in part])
    b = np.array([r["target_gpu_ns"]/1e6 for r in part])
    assert np.linalg.matrix_rank(a) == 8
    for x in (a[:, :-1], a):
        coeff = np.linalg.lstsq(x, b, rcond=None)[0]
        print("RMSE ms", round(np.mean((b-x@coeff)**2)**.5, 4))
    print("us per requested MB", round(coeff[-1]*1000, 2))
    print("width, count, target graph ms")
    for width in WIDTHS:
        group = [r for r in part if r["width"] == width]
        print(width, len(group), round(sum(r["target_gpu_ns"] for r in group)/1e6, 3))


def table(name):
    with (B / name).open() as f:
        return list(csv.DictReader(f))


def gaps_by_start(version, variant, *, expected_pages=None):
    """Check every burst against the reference before attributing host-side gaps."""
    rows = table("coding150k.csv")
    ref = {(r["start"], r["seed"]): r for r in rows if r["build"] == "v50"}
    clocks = table(version + "-pacing.csv")
    widths = table(version + "-seed-widths.csv")
    plan = [{k: v if k == "start" else int(v) for k, v in row.items()}
            for row in table("v50-demand.csv")]
    assert len(ref) == 12 and len(plan) == 1036
    assert all(0 <= d["compulsory_bytes"] <= d["expert_bytes"] for d in plan)
    for start in "AB":
        paired = []
        for seed in range(16, 22):
            run, = [r for r in rows if r["build"] == version and r["start"] == start and int(r["seed"]) == seed]
            base = ref[start, str(seed)]
            if expected_pages is not None:
                base = dict(base, kv_link_bytes=str(8192 * expected_pages[seed - 16]))
            assert all(run[k] == base[k] for k in ("visible", "eos", "rounds", "accepted", "proposals",
                                                   "misses", "link_bytes", "kv_link_bytes", "output_ids_sha256"))
            part = [d for d in plan if d["start"] == start.lower() and d["seed"] == seed]
            assert sum(d["misses"] for d in part) == int(run["misses"])
            assert sum(d["expert_bytes"] for d in part) == int(run["link_bytes"])
            assert [d["round"] for d in part] == list(range(int(run["rounds"])))
            for w in WIDTHS:
                row, = [r for r in widths if r["start"] == start and int(r["seed"]) == seed and int(r["width"]) == w]
                assert sum(d["width"] == w for d in part) == int(row["rounds"])
            clock, = [r for r in clocks if r["label"] == f"v4-{version}-live-{variant}-"+start.lower()
                      and int(r["reply"]) == seed-16]
            gaps = list(map(int, clock["gaps_100ns"].split()))
            assert len(gaps)+1 == int(run["visible"])
            assert abs(sum(gaps)/1e4-float(run["stream_ms"])) < .001
            offsets, pos = [], 0
            for d in part:
                offsets.append(pos)
                pos += d["keep"]
            assert pos == len(gaps)+1
            assert offsets == [j for j, g in enumerate(gaps) if g > 10000]
            paired += [dict(d, gap=gaps[i]/1e4) for d, i in zip(part, offsets, strict=True)]

        # No graph construction in the five warm replies. The response variable
        # is the entire visible gap, including draft, target and previous replay.
        warm = [d for d in paired if d["seed"] != 16]
        assert len(warm) == 424
        yield start, warm


def delivery(version="v52", variant="prime"):
    import numpy as np
    for start, warm in gaps_by_start(version, variant):
        groups = sorted({(d["seed"], d["width"]) for d in warm})
        replays = sorted({d["prior_replay"] for d in warm} - {0})
        x = np.array([[*((d["seed"], d["width"]) == key for key in groups),
                      *(d["prior_replay"] == k for k in replays),
                      d["distinct"]/1000., d["expert_bytes"]/1e6] for d in warm])
        y = np.array([d["gap"] for d in warm])
        assert np.linalg.matrix_rank(x) == x.shape[1]
        print("Warm delivery", start, "rounds", len(y))
        for design in (x[:, :-1], x):
            fit = np.linalg.lstsq(design, y, rcond=None)[0]
            print("RMSE ms", round(np.mean((y-design@fit)**2)**.5, 4))
        print("us per requested MB", round(1000*fit[-1], 2))
        for seed in (17, 20):
            part = [d for d in warm if d["seed"] == seed]
            payload = sum(d["expert_bytes"] for d in part)/1e6
            first = sum(d["compulsory_bytes"] for d in part)/1e6
            print(seed, "rounds with misses", sum(d["misses"] > 0 for d in part),
                  "requested MB", round(payload, 3), "initially absent first uses MB", round(first, 3),
                  "associated ms", round(payload*fit[-1], 2),
                  "other ms", round((payload-first)*fit[-1], 2))


def compare_gaps():
    """Contrast matched verification gaps, excluding the first request."""
    from statistics import median
    old = gaps_by_start("v52", "prime")
    new = gaps_by_start("v53", "both")
    for (key, a), (other, b) in zip(old, new, strict=True):
        assert key == other and len(a) == len(b) == 424
        pairs = []
        for x, y in zip(a, b, strict=True):
            assert {k: v for k, v in x.items() if k != "gap"} == {k: v for k, v in y.items() if k != "gap"}
            pairs.append((x, x["gap"] - y["gap"]))
        print("Start", key, "matched warm gaps (positive means faster on v53)")
        print("seed widths misses n v52_ms saved_ms median_saved_us faster")
        for seed in (None, 17):
            for shape, widths in (("short", (1, 2, 3)), ("wide", (4, 6, 8))):
                for miss in (False, True):
                    group = [(x["gap"], dt) for x, dt in pairs if (seed is None or x["seed"] == seed)
                             and x["width"] in widths and bool(x["misses"]) == miss]
                    times, changes = zip(*group)
                    print(seed or "all", shape, int(miss), len(group), round(sum(times), 3),
                          round(sum(changes), 3), round(1000*median(changes), 2),
                          sum(dt > 0 for dt in changes))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["--v53"]:
        compare_gaps()
        delivery("v53", "both")
        sys.exit(0)
    if sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use no arguments, --v53 or export")
    if sys.argv[1:] == ["export"]:
        records = extract()
        with OUT.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    with OUT.open() as f:
        report([{k: int(v) for k,v in row.items()} for row in csv.DictReader(f)])
    delivery()
