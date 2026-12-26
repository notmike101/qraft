"""Check QSA index scoring timings and optionally audit local engine recordings."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

BENCH = Path("benchmarks")
SAVED = ["v42-" + x for x in ("ref", "qsa", "qsa2", "ref2")]
CONTROL = ["v4-v41-live-out-" + x for x in "ab"]
LIVE = ["v4-v42-live-qsa-" + x for x in "ab"]
AGENT = ["agent41-cache-out", "agent42-cache-qsa"]
# Arm, grid for each changed width. Scalar verification keeps the control.
CONFIG = {2: (35, 512), 3: (7, 128), 4: (18, 128), 6: (35, 512), 8: (35, 512), 256: (35, 16)}
SUBSET = (0, 7, 14, 15, 18, 19, 23, 24, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36)


def layout(name):
    """Reproduce the harness order, including the scalar-only trials."""
    screen = name == "screen"
    for p in ([150000] if screen else [32768, 75000, 150000, 198000, 252000]):
        for b in ([1] if screen else []) + list(CONFIG):
            grids = [128, 256, 512, 1024] if screen else [128, 512]
            if b == 256:
                grids = [8, 16, 32, 64] if screen else [8, 16, 32]
            for g in grids:
                arms = range(12) if b == 1 else (range(37) if g in (256, 1024) else SUBSET)
                yield p, b, g, arms


def export():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("screen", "position", "batch", "grid", "arm", "median_us"))
    for tag in ("screen", "context"):
        with (Path("results") / f"v42-{tag}.csv").open(encoding="utf-8-sig") as f:
            trial = csv.DictReader(f)
            for p, b, g, arms in layout(tag):
                data = {a: [] for a in arms}
                for i in range(6):
                    for a in (reversed(arms) if i % 2 else arms):
                        r = next(trial)
                        assert [int(r[k]) for k in ("position", "batch", "grid", "arm", "pass")] == [p, b, g, a, i]
                        us = float(r["us"])
                        assert math.isfinite(us) and us > 0
                        data[a].append(us)
                for a in arms:
                    writer.writerow((tag, p, b, g, a, f"{median(data[a]):.6f}"))
            assert next(trial, None) is None


def published():
    with (BENCH / "v42-index.csv").open() as f:
        data = list(csv.DictReader(f))
    times = {(r["screen"], int(r["position"]), int(r["batch"]), int(r["grid"]), int(r["arm"])):
             float(r["median_us"]) for r in data}
    expected = {(tag, p, b, g, a) for tag in ("screen", "context")
                for p, b, g, arms in layout(tag) for a in arms}
    assert len(data) == len(times) and set(times) == expected
    assert all(math.isfinite(t) and t > 0 for t in times.values())
    print("screen position batch arm grid old_us new_us saved_pct")
    for tag in ("screen", "context"):
        for p, b, g, arms in layout(tag):
            if b not in CONFIG or g != CONFIG[b][1]:
                continue
            a = CONFIG[b][0]
            old, new = (times[tag, p, b, g, j] for j in (0, a))
            print(tag, p, b, a, g, round(old, 2), round(new, 2), round(100-100*new/old, 2))


def traffic():
    """Check replay totals against live requests and summarize the tradeoff."""
    with (BENCH / "v42-reuse.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (BENCH / "coding150k.csv").open() as f:
        fixed = [r for r in csv.DictReader(f) if r["build"] == "v42" and r["start"] == "A"]
    with (BENCH / "sessions.csv").open() as f:
        turns = [r for r in csv.DictReader(f) if r["session"] == AGENT[1]]
    assert len(rows) == 44 and len(fixed) == 6 and len(turns) == 4
    for name, live, column in (("fixed", fixed, "link_bytes"), ("agent", turns, "expert_bytes")):
        sub = [r for r in rows if r["workload"] == name]
        first, future, *policies = sub
        assert first["policy"] == "first_access" and future["policy"] == "future"
        keys = {(float(r["recent_weight"]), float(r["recent_decay"]), float(r["known_credit"]))
                for r in policies if r["policy"] == "replay"}
        expected = {(w, d, c) for w, d in [(0, 0)] + [(w, d) for w in (.5, 2, 8) for d in (.90, .97, .99)]
                    for c in ([1, .25, 0] if name == "agent" else [1])}
        assert keys == expected and len(policies) == len(expected)
        base = policies[0]
        assert float(base["recent_weight"]) == 0 and float(base["known_credit"]) == 1
        assert int(base["total_bytes"]) == sum(int(r[column]) for r in live)
        assert int(base["first_verify_bytes"]) == int(live[0][column])
        assert int(base["misses"]) == sum(int(r["misses"]) for r in live)
        for r in sub:
            assert int(r["total_bytes"]) == int(r["verify_bytes"]) + int(r["known_bytes"])
            assert int(r["verify_bytes"]) >= int(r["first_verify_bytes"]) >= int(first["first_verify_bytes"])
        assert int(first["total_bytes"]) <= int(future["total_bytes"])
        assert int(future["total_bytes"]) <= min(int(r["total_bytes"]) for r in policies)
        for field in ("first_verify_bytes", "verify_bytes", "total_bytes"):
            best = min(policies, key=lambda r: int(r[field]))
            print(name, field, "control", base[field], "lowest", best[field], "recent weight, decay, known",
                  best["recent_weight"], best["recent_decay"], best["known_credit"])


def validate(labels):
    from compare16 import process, signatures
    from compare19 import check

    check(labels, switch="--score-panel", marker="qsa")
    binary = process("v42-qsa")[1]["sha256"]
    for label in labels:
        folder, meta = process(label)
        enabled = "qsa" in label
        assert signatures(folder, "score_panel=") == (["score_panel=1"] if enabled else [])
        if label not in CONTROL:
            assert meta["sha256"] == binary
        args = meta["args"][1:]
        if enabled:
            args.remove("--score-panel")
        if label in SAVED:
            assert args == process("v41-out")[1]["args"][1:]
        else:
            assert args == json.loads((BENCH / "v41-args.json").read_bytes())


def agent():
    from check39 import compare_turns
    from compare19 import check

    check(AGENT, agent=True, switch="--score-panel", marker="qsa")
    compare_turns(*AGENT, LIVE[0], "score_panel")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    args = sys.argv[1:]
    if not args:
        published()
    elif args == ["traffic"]:
        traffic()
    elif args == ["export"]:
        export()
    elif args == ["blocks"]:
        from check38 import blocks
        blocks("v42")
    elif args in (["saved"], ["fixed"]):
        validate(SAVED if args == ["saved"] else CONTROL + LIVE)
    elif args == ["widths"]:
        from check38 import width_table
        width_table(SAVED + CONTROL + LIVE)
    elif args == ["timing"]:
        from check40 import verify_times
        with (BENCH / "v42-widths.csv").open() as f:
            data = list(csv.DictReader(f))
        assert {r["label"] for r in data} == set(SAVED + CONTROL + LIVE)
        verify_times(data, SAVED[::3], SAVED[1:3])
        verify_times(data, CONTROL, LIVE)
    elif args == ["prefill"]:
        from check40 import prefill
        prefill(CONTROL + LIVE)
    elif args == ["agent"]:
        agent()
    elif args == ["sessions"]:
        from check39 import session_widths
        session_widths(LIVE + AGENT)
    else:
        raise ValueError("expected export, traffic, blocks, saved, fixed, widths, timing, prefill, agent or sessions")
