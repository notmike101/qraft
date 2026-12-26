"""Recalculate Q8 launch comparisons or audit the original 150K archives."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

BENCH = Path("benchmarks")
WIDTHS = (1, 2, 3, 4, 6, 8)
SAVED = ["v41-" + x for x in ("ref", "out", "out2", "ref2")]
CONTROL = ["v4-v40-live-tile-" + x for x in "ab"]
LIVE = ["v4-v41-live-out-" + x for x in "ab"]
AGENT = ["agent40-cache-tile", "agent41-cache-out"]
OUTPUT = {2: 1, 6: 6, 8: 7}
INPUT = {("DeltaNet", 8): 2, ("QSA", 4): 7, ("QSA", 8): 8}
LAYERS = {"DeltaNet": 30, "QSA": 10}


def records(tag, joint):
    """Check each raw pass and its execution order before taking medians."""
    label = "joint" if joint else "full"
    arms, passes = (11, 8) if joint else (19, 10)
    with (Path("results") / f"v41-{label}-{tag}.csv").open(encoding="utf-8-sig") as f:
        for j, line in enumerate(f):
            if joint:
                row = dict(part.split("=") for part in line.split())
                name = {"0": "DeltaNet", "1": "QSA"}[row["qsa"]]
                w, i, p, size = (int(row[k]) for k in ("width", "arm", "pass", "exact"))
                value = float(row["us"])
                assert w in WIDTHS[1:] and size == w * (9216 if name == "QSA" else 12352)
            else:
                key, width, arm, rep, n, us = line.strip().split(",")
                name = {"blk.0.ssm_out.weight": "DeltaNet", "blk.3.attn_output.weight": "QSA"}[key]
                w, i, p, size, value = int(width), int(arm), int(rep), int(n), float(us)
                assert w in WIDTHS and size == w * 2048
            assert p == j // arms % passes
            assert i == (arms-1-j % arms if p % 2 else j % arms)
            assert math.isfinite(value) and value > 0
            yield name, w, i, value


def export():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("screen", "projection", "layer", "width", "arm", "median_us"))
    for tag in "ab":
        for joint in (False, True):
            samples = defaultdict(list)
            for name, width, arm, us in records(tag, joint):
                samples[name, width, arm].append(us)
            assert len(samples) == (110 if joint else 228)
            for key, values in sorted(samples.items()):
                assert len(values) == (8 if joint else 10)
                writer.writerow([tag, "input" if joint else "output", *key, f"{median(values):.6f}"])


def published():
    with (BENCH / "v41-matrices.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["screen"], r["projection"], r["layer"], int(r["width"]), int(r["arm"])):
            float(r["median_us"]) for r in rows}
    expected = {(tag, proj, layer, w, arm) for tag in "ab" for layer in LAYERS
                for proj, widths, count in (("output", WIDTHS, 19), ("input", WIDTHS[1:], 11))
                for w in widths for arm in range(count)}
    assert set(data) == expected and len(rows) == len(expected)
    assert all(math.isfinite(us) and us > 0 for us in data.values())
    print("projection layer width arm control_us candidate_us saved_pct_a saved_pct_b")
    savings = defaultdict(float)
    for proj in ("input", "output"):
        for name, count in LAYERS.items():
            for w in WIDTHS:
                arm = INPUT.get((name, w)) if proj == "input" else OUTPUT.get(w)
                if not arm:
                    continue
                a = [data[tag, proj, name, w, 0] for tag in "ab"]
                b = [data[tag, proj, name, w, arm] for tag in "ab"]
                pct = [100*(1-y/x) for x, y in zip(a, b)]
                assert min(pct) > 3
                savings[w] += count*(sum(a)-sum(b))/2
                print(proj, name, w, arm, round(sum(a)/2, 3), round(sum(b)/2, 3),
                      *(round(x, 2) for x in pct))
    print("estimated us saved per round by width", [round(savings[w], 2) for w in WIDTHS])
    with (BENCH / "v40-session-widths.csv").open() as f:
        sessions = list(csv.DictReader(f))
    for name in (CONTROL[0], AGENT[0]):
        counts = {int(r["width"]): int(r["rounds"]) for r in sessions if r["label"] == name}
        assert set(counts) == set(WIDTHS)
        print(name, "estimated us per round saved",
              round(sum(n*savings[w] for w,n in counts.items())/sum(counts.values()), 2))


def validate(labels):
    from compare16 import process, signatures
    from compare19 import check

    check(labels, switch="--row-q8", marker="out")
    binary = process("v41-out")[1]["sha256"]
    for label in labels:
        folder, meta = process(label)
        enabled = "out" in label
        assert signatures(folder, "row_q8=") == (["row_q8=1"] if enabled else [])
        if label not in CONTROL:
            assert meta["sha256"] == binary
        args = meta["args"][1:]
        if enabled:
            args.remove("--row-q8")
        if label in SAVED:
            assert args == process("v40-tile")[1]["args"][1:]
        else:
            assert args == json.loads((BENCH / "v40-args.json").read_bytes())


def agent():
    from check39 import compare_turns
    from compare19 import check

    check(AGENT, agent=True, switch="--row-q8", marker="out")
    compare_turns(*AGENT, LIVE[0], "row_q8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    args = sys.argv[1:]
    if not args:
        published()
    elif args == ["export"]:
        export()
    elif args == ["blocks"]:
        from check38 import blocks
        blocks("v41")
    elif args in (["saved"], ["fixed"]):
        validate(SAVED if args == ["saved"] else CONTROL + LIVE)
    elif args == ["widths"]:
        from check38 import width_table
        width_table(SAVED + CONTROL + LIVE)
    elif args == ["timing"]:
        from check40 import verify_times
        with (BENCH / "v41-widths.csv").open() as f:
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
        raise ValueError("expected export, blocks, saved, fixed, widths, timing, prefill, agent or sessions")
