"""Verify batched BF16 projection timings, inputs and speculative work."""
import csv
import sys
from statistics import mean

import check46
from check46 import B, FIELDS

BASE = check46.LIVE
LIVE = ["v4-v47-live-ple-" + s for s in "ab"]
SAVED = ["v47-" + s for s in ("base", "ple", "ple2", "base2")]
AGENT = [check46.AGENT[1], "agent47-cache-ple"]


def screen():
    with (B / "v47-ple.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {}
    for r in rows:
        key = tuple(int(r[k]) for k in ("order", "rows", "width", "mode"))
        assert int(r["exact"]) == key[1] * key[2] and key not in data
        data[key] = float(r["median_us"])
        assert data[key] > 0
    assert len(data) == 2*2*6*7
    print("rows width mode reference_us selected_us saved_pct_A saved_pct_B")
    costs = {}
    for m in (8192, 2048):
        for width in (1, 2, 3, 4, 6, 8):
            mode = 0 if width == 1 else 2 if width <= 4 else 1
            times = [[data[o, m, width, k] for o in (0, 1)] for k in range(7)]
            base, active = times[0], times[mode]
            assert all(a <= b for a, b in zip(active, base))
            print(m, width, mode, round(mean(base), 3), round(mean(active), 3),
                  *(round(100*(1-a/b), 2) for a, b in zip(active, base)))
            costs[width] = costs.get(width, 0.) + mean(base) - mean(active)
    with (B / "v46-session-widths.csv").open() as f:
        widths = list(csv.DictReader(f))
    for label in BASE + AGENT[:1]:
        samples = [r for r in widths if r["label"] == label]
        assert len(samples) == 6
        saved = sum(int(r["rounds"])*costs[int(r["width"])] for r in samples)
        print(label, "estimated saving from isolated timings only", round(saved/1000, 3), "ms")


def validate(labels, agent=False):
    from compare16 import process, signatures
    from compare18 import compare
    from check45 import validate_ranks

    validate_ranks()
    compare(labels, agent, ("--ple-rows",), draft_rows={k: 24576 for k in labels})
    reference = None
    for label in labels:
        folder, meta = process(label)
        args = meta["args"][1:]
        on = label in LIVE + SAVED[1:3] + AGENT[1:]
        if on or label in SAVED:
            assert meta["sha256"] == process(SAVED[0])[1]["sha256"]
        assert args.count("--ple-rows") == int(on)
        assert signatures(folder, "ple_rows=") == (["ple_rows=1"] if on else [])
        assert signatures(folder, "rotate_state=") == ["rotate_state=1 delta_bank_bytes=62914560"]
        assert signatures(folder, "source_ranks=") == ["source_ranks=22727"]
        assert args[args.index("--source-ranks")+1] == "benchmarks/python314.ids"
        info, = signatures(folder, "diagnostic=")
        assert info.endswith(" vocab=24576 target_vocab=248320")
        assert ("--future-kv" in args) == (label not in SAVED)
        if on:
            args.remove("--ple-rows")
        if agent:
            args[args.index("--agent-session")+1] = "history"
        parts = [dict(item.split("=") for item in line.split()) for line in signatures(folder, "run=")]
        work = [[r[k] for k in FIELDS[:7]] for r in parts]
        requests = signatures(folder, ("widths_123468 ", "bank_steps=", "kv_misses=", "expert_cache ",
                                        "future_sweep ", "sweep_space=", "agent_done="))
        if reference is None:
            reference = args, work, requests
        assert reference == (args, work, requests), label
    if agent:
        from check39 import compare_turns
        compare_turns(*labels, LIVE[0], "ple_rows")
    print("Matched full vocabulary, settings, output IDs, exact work and cache requests")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    task = sys.argv[1:]
    if task == ["screen"]:
        screen()
    elif task in ([], ["saved"]):
        if task:
            check46.saved(SAVED, "v47-saved.csv", validate)
        check46.report(SAVED, "v47-saved.csv", "ple", "v46")
    elif task == ["fixed"]:
        validate(BASE + LIVE)
    elif task == ["agent"]:
        validate(AGENT, True)
    elif task == ["prefill"]:
        from check45 import prefill
        prefill(BASE + LIVE)
    elif task == ["budget"]:
        from budget45 import report
        report(("v46", "banks"), ("v47", "ple"))
    elif task in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if task == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("unknown audit")
