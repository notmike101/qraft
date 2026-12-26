"""Reproduce vocabulary projection screens or audit local v40 archives."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

WIDTHS = (1, 2, 3, 4, 6, 8)
# Arm numbers in tests/signed_head.cu compiled with Q4_MORE_HEAD.
SELECTED = {1: 0, 2: 1, 3: 10, 4: 5, 6: 1, 8: 2}
BENCH = Path("benchmarks")
SAVED = ["v40-" + suffix for suffix in ("ref", "tile", "tile2", "ref2")]
CONTROL = ["v4-v39-live-shift-" + s for s in "ab"]
LIVE = ["v4-v40-live-tile-" + s for s in "ab"]
AGENT = ["agent39-cache-shift", "agent40-cache-tile"]


def screen(file):
    # Each row is the mean time for eight launches. Each pass runs all
    # variants in ascending or descending order, including the v39 control.
    with file.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert len(rows) == len(WIDTHS) * 8 * 13
    values = {(t, i): [] for t in WIDTHS for i in range(13)}
    for index, (t, arm, rep, size, us) in enumerate(rows):
        block, ordinal = divmod(index, 13)
        ti, p = divmod(block, 8)
        w, i = WIDTHS[ti], 12 - ordinal if p % 2 else ordinal
        assert (int(t), int(arm), int(rep), int(size)) == (w, i, p, 248320*w)
        assert math.isfinite(float(us)) and float(us) > 0
        values[w, i].append(float(us))
    print(file.name, "width, best arm, selected arm, control us, selected us, reduction %")
    for w in WIDTHS:
        times = [median(values[w, i]) for i in range(13)]
        best = times.index(min(times))
        arm = best if file.stem == "v40-tile" else SELECTED[w]
        print(w, best, arm, round(times[0], 3), round(times[arm], 3),
              round(100*(1-times[arm]/times[0]), 2))
    return values


def validate(labels):
    from compare16 import process, signatures
    from compare19 import check

    check(labels, switch="--tile-head", marker="tile")
    binary = process("v40-tile")[1]["sha256"]
    for label in labels:
        folder, meta = process(label)
        enabled = "tile" in label
        assert signatures(folder, "tile_head=") == (["tile_head=1"] if enabled else [])
        if label not in CONTROL:
            assert meta["sha256"] == binary
        args = meta["args"][1:]
        if enabled:
            args.remove("--tile-head")
        if label in SAVED:
            assert args == process("v39-shift")[1]["args"][1:]
        else:
            assert args == json.loads((BENCH / "v39-args.json").read_bytes())


def prefill(labels=None):
    """Extract measured prefill segments and scheduled weight payload separately."""
    import re
    from compare16 import process, signatures

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("label", "load_ms", "first_37632_s", "next_37632_s", "third_37632_s",
                     "next_36864_s", "last_240_s", "sweep_copies", "sweep_bytes", "prefill_ms",
                     "first_token_ms"))
    if labels is None:
        labels = CONTROL + LIVE
    for label in labels:
        folder, _ = process(label)
        pairs = [line.split() for line in signatures(folder, "prefill pos=")]
        pos = [int(row[1].split("=")[1]) for row in pairs]
        assert pos == [37632, 75264, 112896, 149760, 150000]
        times = [0.] + [float(row[2].split("=")[1]) for row in pairs]
        parts = [round(t1-t0, 3) for t0, t1 in zip(times, times[1:])]
        assert min(parts) > 0
        sweep, = signatures(folder, "sweep_space=")
        copies, payload = map(int, re.search(r"sweep_copies=(\d+) sweep_bytes=(\d+)", sweep).groups())
        diagnostic, = signatures(folder, "diagnostic=fresh ")
        load = float(re.search(r"load_ms=([0-9.]+)", diagnostic)[1])
        pre = float(signatures(folder, "prefill_ms=")[0].split("=")[1])
        with (folder / "timings.csv").open() as f:
            first = float(next(csv.DictReader(f))["ttft_ms"])
        assert first > pre >= 1000 * times[-1]
        writer.writerow((label, load, *parts, copies, payload, pre, first))


def agent():
    from check39 import compare_turns
    from compare19 import check

    check(AGENT, agent=True, switch="--tile-head", marker="tile")
    compare_turns(*AGENT, LIVE[0], "tile_head")


def verify_times(rows, reference, trial):
    rows = [r for r in rows if r["label"] in reference + trial]
    samples = {(r["label"], int(r["width"])): r for r in rows}
    assert len(rows) == len(samples)
    assert len(reference) == len(trial)
    assert set(samples) == {(label, width) for label in reference + trial for width in WIDTHS}
    total_ms = 0.0
    rounds = 0
    print("width, rounds per process, control ms, tiled ms, saved us per round")
    for width in WIDTHS:
        data = [samples[label, width] for label in reference + trial]
        assert len({(r["rounds"], r["accepted"]) for r in data}) == 1
        assert all(0 < float(r["verify_ms"]) <= float(r["total_ms"]) for r in data)
        count = int(data[0]["rounds"])
        a, b = [sum(float(samples[name, width]["verify_ms"]) for name in labels)
                for labels in (reference, trial)]
        print(width, count, round(a, 2), round(b, 2), round(1000*(a-b)/count/len(trial), 2))
        rounds += count
        total_ms += a-b
    print("overall", rounds, "rounds per process,", round(total_ms, 3), "ms saved across all pairs")


def published():
    screen(BENCH / "v40-tile.csv")
    for key in ("more", "repeat"):
        times = screen(BENCH / f"v40-{key}.csv")
        for width in WIDTHS[1:]:
            assert median(times[width, SELECTED[width]]) < median(times[width, 0])
    # Estimate only the effect on the output projection. Do not treat
    # multiplying isolated times by observed counts as a generation result.
    with (BENCH / "v39-session-widths.csv").open() as f:
        counts = list(csv.DictReader(f))
    for label in (CONTROL[0], AGENT[0]):
        freq = {int(r["width"]): int(r["rounds"]) for r in counts if r["label"] == label}
        assert set(freq) == set(WIDTHS)
        saved = sum(n*(median(times[w, 0])-median(times[w, SELECTED[w]])) for w,n in freq.items())
        print(label, "estimated us saved per round using repeat screen", round(saved/sum(freq.values()), 2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    args = sys.argv[1:]
    if args == ["timing"]:
        print("Saved prefix")
        print("The first and last runs were controls.")
        with (BENCH / "v40-widths.csv").open() as f:
            data = list(csv.DictReader(f))
        assert {r["label"] for r in data} == set(SAVED + CONTROL + LIVE)
        verify_times(data, SAVED[::3], SAVED[1:3])
        print("Fresh starts and prefix hits")
        verify_times(data, CONTROL, LIVE)
    elif not args:
        published()
    elif args == ["prefill"]:
        prefill()
    elif args == ["agent"]:
        agent()
    elif args == ["sessions"]:
        from check39 import session_widths
        session_widths(LIVE + AGENT)
    elif args == ["blocks"]:
        from check38 import blocks
        blocks("v40")
    elif args == ["widths"]:
        from check38 import width_table
        width_table(SAVED + CONTROL + LIVE)
    elif args == ["saved"] or args == ["fixed"]:
        validate(SAVED if args == ["saved"] else CONTROL + LIVE)
    else:
        raise ValueError("expected timing, prefill, blocks, widths, saved, fixed, agent, sessions or no arguments")
