"""Check v44 cold expert scheduling. Only regeneration needs local recordings."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path("benchmarks")
MODES = {"ref": "", "fuse": "--cold-gate", "split": "--cold-separate"}
ORDER = ("ref", "fuse", "split", "split2", "fuse2", "ref2")
SAVED = ["v44-" + x for x in ORDER]


def saved():
    from compare16 import process, signatures
    from compare19 import check
    original = process("v43-both")[1]["args"][1:]
    binary = process(SAVED[0])[1]["sha256"]
    seen = set()
    for i, (mode, flag) in enumerate(MODES.items()):
        names = [s for s in SAVED if mode in s or "ref" in s]
        if i:
            check(names, switch=flag, marker=mode)
        for label in names:
            if label in seen:
                continue
            seen.add(label)
            root, meta = process(label)
            assert meta["sha256"] == binary
            assert meta["args"][1:] == original + ([flag] if flag else [])
            assert signatures(root, "cold_gate=") == ([f"cold_gate={i}"] if i else [])
    assert seen == set(SAVED)


def streams():
    from compare16 import process
    keys = "seed visible eos rounds proposals accepted rollbacks misses link_bytes kv_link_bytes visible_ms".split()
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["label", *keys])
    for label in SAVED:
        root, _ = process(label)
        with (root / "timings.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 6
        for row in rows:
            w.writerow([label] + [row[key] for key in keys])


def timing():
    from check40 import verify_times
    with (ROOT / "v44-widths.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "v44-streams.csv").open() as f:
        streams = list(csv.DictReader(f))
    assert len(streams) == 6*len(SAVED) and len(rows) == len(streams)
    assert {r["label"] for r in rows} == set(SAVED)
    ref = {}
    def speed(labels):
        tmp = [r for r in streams if r["label"] in labels]
        for label in labels:
            sub = [r for r in tmp if r["label"] == label]
            assert [int(r["seed"]) for r in sub] == list(range(16, 22))
            assert sum(int(r["visible"])-1 for r in sub) == 2125
            assert sum(int(r["rounds"]) for r in sub) == 545
            for r in sub:
                fields = {k:v for k,v in r.items() if k not in ("label","visible_ms")}
                assert ref.setdefault(r["seed"], fields) == fields
                assert r["eos"] == "1" and float(r["visible_ms"]) > 0
        return 1000*2125*len(labels) / sum(float(r["visible_ms"]) for r in tmp)
    for i, key in enumerate(MODES):
        pair = [SAVED[i], SAVED[-1-i]]
        print(key, "first, reverse, pooled tok/s", *(round(v, 5) for v in (speed(pair[:1]), speed(pair[1:]), speed(pair))))
        if i:
            verify_times(rows, [SAVED[0], SAVED[-1]], pair)


def export():
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow("trial type width misses mode median_us".split())
    for trial in "ab":
        with open(f"results/v44-gate-{trial}.csv", encoding="utf-8-sig") as f:
            it = csv.DictReader(f)
            for kind in (12,13):
                for width in (2,3,4,6,8):
                    for misses in (0,1,2,4,8):
                        data = [[], [], []]
                        for p in range(8):
                            for i in range(3):
                                mode = 2-i if p % 2 else i
                                r = next(it)
                                assert [int(r[k]) for k in ("type","width","misses","pass","mode")] == [
                                    kind,width,misses,p,mode]
                                data[mode].append(float(r["us"]))
                        for mode,samples in enumerate(data):
                            w.writerow((trial,kind,width,misses,mode,f"{median(samples):.6f}"))
            assert next(it,None) is None


def screen():
    with (ROOT / "v44-gate.csv").open() as f:
        data = list(csv.DictReader(f))
    grid = {(r["trial"], *(int(r[k]) for k in ("type","width","misses","mode"))): float(r["median_us"]) for r in data}
    assert len(data) == len(grid) == 300 and all(0 < f < 1e6 for f in grid.values())
    print("width misses control_us fused_us separate_us paired_wins_fused paired_wins_separate")
    for width in (2,3,4,6,8):
        for misses in (0,1,2,4,8):
            samples = [[grid[run,k,width,misses,m] for k in (12,13) for run in "ab"] for m in range(3)]
            print(width, misses, *(round(median(ls),3) for ls in samples),
                  *(sum(v < t for v,t in zip(s,samples[0])) for s in samples[1:]))


CONTROL = ["v4-v43-live-both-" + x for x in "ab"]
LIVE = ["v4-v44-live-split-" + x for x in "ab"]
AGENT = ["agent43-cache-both","agent44-cache-split"]


def compare_live(agent=False):
    from compare16 import process, signatures
    from compare19 import check
    from check39 import compare_turns
    labels = AGENT if agent else CONTROL + LIVE
    check(labels, agent=agent, switch="--cold-separate", marker="split")
    binary = process(SAVED[0])[1]["sha256"]
    for label in labels:
        root, meta = process(label)
        active = "split" in label
        assert "--cold-gate" not in meta["args"]
        assert signatures(root, "cold_gate=") == (["cold_gate=2"] if active else [])
        if active:
            assert meta["sha256"] == binary
        if not agent:
            options = meta["args"][1:]
            if active:
                options.remove("--cold-separate")
            assert options == json.loads((ROOT / "v43-args.json").read_bytes())
    if agent:
        compare_turns(*AGENT, LIVE[0], "cold_separate", log_mode=("cold_gate", "2"))
        for name in ("manifest.json", "turn-0.txt"):
            paths = [Path("results", label+"-inputs", name) for label in AGENT]
            assert paths[0].read_bytes() == paths[1].read_bytes()


def gaps():
    from compare16 import process, signatures
    from decimal import Decimal
    from statistics import quantiles
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow("build start seed intervals stream_ms gap_p50_ms gap_p95_ms max_gap_ms under_100us over_20ms".split())
    for build, labels in (("v43", CONTROL), ("v44", LIVE)):
        for start, label in zip("AB", labels):
            root, _ = process(label)
            rows = signatures(root, "visible_ms ")
            assert len(rows) == 6
            for seed, line in enumerate(rows, 16):
                # Keep the original 0.1 ns timer output units when comparing thresholds.
                stamps = [int(Decimal(x)*10000000) for x in line.split()[1:]]
                d = [b-a for a, b in zip(stamps, stamps[1:])]
                assert min(d) >= 0
                p95 = quantiles(d, n=20, method="inclusive")[18]
                w.writerow([build, start, seed, len(d), sum(d)/1e7, median(d)/1e7, p95/1e7, max(d)/1e7,
                            sum(v < 1000000 for v in d), sum(v > 200000000 for v in d)])


def check_gaps():
    with (ROOT / "coding150k.csv").open() as f:
        recorded = {(r["build"], r["start"], r["seed"]): r for r in csv.DictReader(f)}
    with (ROOT / "v44-gaps.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == 24
    for build in ("v43", "v44"):
        rows = [r for r in samples if r["build"] == build]
        assert {(r["start"], int(r["seed"])) for r in rows} == {(s,i) for s in "AB" for i in range(16,22)}
        for r in rows:
            original = recorded[build,r["start"],r["seed"]]
            assert int(original["visible"]) == 1 + int(r["intervals"])
            for key in ("stream_ms", "gap_p95_ms"):
                assert abs(float(r[key])-float(original[key])) < .000001
            assert 0 <= float(r["gap_p50_ms"]) <= float(r["gap_p95_ms"]) <= float(r["max_gap_ms"])
            assert 0 <= int(r["under_100us"]) <= int(r["intervals"])-int(r["over_20ms"])
        print(build, "intervals, under 100 us, over 20 ms", *(sum(int(r[k]) for r in rows) for k in
              ("intervals", "under_100us", "over_20ms")))
        print("median stream p50 and p95, largest gap in ms", median(float(r["gap_p50_ms"]) for r in rows),
              median(float(r["gap_p95_ms"]) for r in rows), max(float(r["max_gap_ms"]) for r in rows))


def timing_live():
    from check40 import verify_times
    with (ROOT / "v44-fixed-widths.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24 and {r["label"] for r in rows} == set(CONTROL + LIVE)
    verify_times(rows, CONTROL, LIVE)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    args = sys.argv[1:]
    if not args:
        timing()
    elif args == ["gaps"]:
        check_gaps()
    elif args == ["export-gaps"]:
        gaps()
    elif args == ["saved"]:
        saved()
    elif args == ["streams"]:
        streams()
    elif args == ["widths"]:
        from check38 import width_table
        width_table(SAVED)
    elif args == ["export"]:
        export()
    elif args == ["screen"]:
        screen()
    elif args in (["fixed"], ["agent"]):
        compare_live(args == ["agent"])
    elif args == ["fixed-widths"]:
        from check38 import width_table
        width_table(CONTROL + LIVE)
    elif args == ["fixed-timing"]:
        timing_live()
    elif args == ["prefill"]:
        from check40 import prefill
        prefill(CONTROL + LIVE)
    elif args == ["sessions"]:
        from check39 import session_widths
        session_widths(LIVE + AGENT)
    elif args == ["blocks"]:
        from check38 import blocks
        for arm in ("fuse","split"):
            blocks(f"v44-{arm}-check")
    else:
        raise ValueError("expected gaps, export-gaps, saved, streams, widths, export, screen, fixed, fixed-widths, fixed-timing, prefill, agent, sessions or blocks")
