"""Audit the down projection and router screens. Only local regeneration needs a GPU archive."""
import csv
import json
import math
from pathlib import Path
from statistics import median, mean
import sys

BENCH = Path("benchmarks")
WIDTHS = (1, 2, 3, 4, 6, 8)
ROUTER = {1: 3, 2: 6, 3: 9, 4: 9, 6: 13, 8: 13}
CONFIGS = ("ref", "route", "down", "both", "both2", "down2", "route2", "ref2")
SAVED = ["v43-" + x for x in CONFIGS]
CONTROL = ["v4-v42-live-qsa-" + x for x in "ab"]
LIVE = ["v4-v43-live-both-" + x for x in "ab"]
AGENT = ["agent42-cache-qsa", "agent43-cache-both"]


def layout():
    for trial in ("a", "b"):
        for w in WIDTHS:
            yield "router", trial, 0, w, "FP32", 40, 20, 10
    for screen in ("first", "tune"):
        for trial in ("a", "b"):
            for offset in (24, 96):
                for w in WIDTHS[1:]:
                    for name, count in (("Q5_K", 16), ("Q6_K", 24)):
                        yield screen, trial, offset, w, name, count, 14, 8


def samples(screen, trial):
    if screen == "router":
        with open(f"results/v43-router-{trial}.csv", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                yield (0, int(row["batch"]), "FP32", 40, int(row["pass"]), int(row["arm"]), float(row["us"]))
    else:
        tag = ("first" if trial == "a" else "second") if screen == "first" else f"tune-{trial}"
        with open(f"results/v43-{tag}.log", encoding="utf-8-sig") as f:
            for line in f:
                if not line.startswith("tiles "):
                    continue
                r = dict(kv.split("=") for kv in line.split()[1:])
                kind = {"13": "Q5_K", "14": "Q6_K"}[r["type"]]
                yield (int(r["offset"]), int(r["b"]), kind, int(r["layers"]),
                       int(r["pass"]), int(r["arm"]), float(r["us"]))


def export():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("screen trial offset width format layers arm median_us".split())
    files = {}
    for screen, trial, offset, w, kind, n, arms, passes in layout():
        if (screen, trial) not in files:
            files[screen, trial] = samples(screen, trial)
        data = [[] for _ in range(arms)]
        for p in range(passes):
            for i in range(arms):
                arm = arms - 1 - i if p % 2 else i
                *key, value = next(files[screen, trial])
                assert key == [offset, w, kind, n, p, arm], key
                assert math.isfinite(value) and value > 0
                data[arm].append(value)
        for arm, times in enumerate(data):
            writer.writerow((screen, trial, offset, w, kind, n, arm, f"{median(times):.6f}"))
    assert all(next(f, None) is None for f in files.values())


DOWN = {"Q5_K": {2: 4, 3: 9, 4: 9, 6: 4, 8: 4}, "Q6_K": {2: 2, 3: 9, 4: 9, 6: 9, 8: 9}}


def published():
    with (BENCH / "v43-panels.csv").open() as f:
        rows = list(csv.DictReader(f))
    times = {(r["screen"], r["trial"], int(r["offset"]), int(r["width"]), r["format"],
              int(r["layers"]), int(r["arm"])): float(r["median_us"]) for r in rows}
    expected = {(screen, trial, off, w, kind, n, a) for screen, trial, off, w, kind, n, arms, _ in layout()
                for a in range(arms)}
    assert set(times) == expected and len(rows) == len(times)
    assert all(math.isfinite(t) and t > 0 for t in times.values())
    saved = dict.fromkeys(WIDTHS, 0.)
    print("format width arm control_us candidate_us mean_pct min_pct estimated_us_per_block")
    for kind, config, n in [("FP32", ROUTER, 40), ("Q5_K", DOWN["Q5_K"], 16), ("Q6_K", DOWN["Q6_K"], 24)]:
        screen = "router" if n == 40 else "tune"
        for w, a in config.items():
            keys = [(screen, run, off, w, kind, n) for run in "ab" for off in ([0] if n == 40 else [24, 96])]
            orig = [times[k + (0,)] for k in keys]
            new = [times[k + (a,)] for k in keys]
            pct = [100*(1-b/c) for b, c in zip(new, orig)]
            assert min(pct) > 0
            diff = (mean(orig)-mean(new))*n
            saved[w] += diff
            print(kind, w, a, *(round(t, 3) for t in (mean(orig), mean(new), mean(pct), min(pct), diff)))
    with (BENCH / "v42-session-widths.csv").open() as f:
        rows = list(csv.DictReader(f))
    for label in (CONTROL[0], AGENT[0]):
        counts = {int(r["width"]): int(r["rounds"]) for r in rows if r["label"] == label}
        assert set(counts) == set(WIDTHS)
        print(label, "estimated us per round", round(sum(saved[w]*counts[w] for w in WIDTHS)/sum(counts.values()), 2))


def validate(labels):
    from compare16 import process, signatures
    from compare19 import check

    if labels == SAVED:
        # Compare each single change and the combined switch with the same two controls.
        for tag, option, rest in (("route", "--route-panel", ()), ("down", "--panel-down", ()),
                                  ("both", "--route-panel", ("--panel-down",))):
            rows = [s for s in SAVED if tag in s or "ref" in s]
            check(rows, switch=option, marker=tag, additional=rest)
    else:
        check(labels, switch="--route-panel", marker="both", additional=("--panel-down",))
    binary = process("v43-both")[1]["sha256"]
    for label in labels:
        folder, meta = process(label)
        if label not in CONTROL:
            assert meta["sha256"] == binary
        args = meta["args"][1:]
        for name, flag in (("route", "route_panel"), ("down", "panel_down")):
            enabled = name in label or "both" in label
            assert signatures(folder, flag + "=") == ([flag+"=1"] if enabled else [])
            if enabled:
                args.remove("--"+flag.replace("_", "-"))
        if label in SAVED:
            assert args == process("v42-qsa")[1]["args"][1:]
        else:
            assert args == json.loads((BENCH / "v42-args.json").read_bytes())


def agent():
    from check39 import compare_turns
    from compare19 import check
    from compare16 import process, signatures
    check(AGENT, agent=True, switch="--route-panel", marker="both", additional=("--panel-down",))
    root, _ = process(AGENT[-1])
    assert signatures(root, "panel_down=") == ["panel_down=1"]
    assert json.loads((root / "agent.json").read_bytes())["panel_down"]
    compare_turns(*AGENT, LIVE[0], "route_panel")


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
        blocks("v43")
    elif args in (["saved"], ["fixed"]):
        validate(SAVED if args == ["saved"] else CONTROL + LIVE)
    elif args == ["widths"]:
        from check38 import width_table
        width_table(SAVED + CONTROL + LIVE)
    elif args == ["timing"]:
        from check40 import verify_times
        with (BENCH / "v43-widths.csv").open() as f:
            data = list(csv.DictReader(f))
        assert {r["label"] for r in data} == set(SAVED + CONTROL + LIVE)
        for i in (1, 2, 3):
            print("saved prefix", CONFIGS[i])
            verify_times(data, [SAVED[0], SAVED[-1]], [SAVED[i], SAVED[-1-i]])
        print("two fresh starts")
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
