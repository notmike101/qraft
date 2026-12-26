"""Check residual mixing arithmetic, timing coverage and speculative work."""
import csv
import math
import sys
from statistics import mean

import check46
import check47
from check46 import B, FIELDS

BASE = check47.LIVE
LIVE = ["v4-v48-live-mix-" + s for s in "ab"]
SAVED = ["v48-" + s for s in ("base", "mix", "mix2", "base2")]
AGENT = [check47.AGENT[1], "agent48-cache-mix"]
# Rows in tests/mix_rows.cu. Zero is the original kernel.
MODES = {"down": {2: 12, 3: 14, 4: 16, 6: 16, 8: 16},
         "mix": {1: 6, 2: 10, 3: 12, 4: 16, 6: 18, 8: 20}}
PICKS = {1: 3, 2: 6, 3: 10, 4: 0, 6: 17, 8: 0}


def screen():
    with (B / "v48-mix.csv").open() as f:
        records = list(csv.DictReader(f))
    data = {}
    for r in records:
        stage = r["stage"]
        order, width, mode = (int(r[k]) for k in ("order", "width", "mode"))
        key = (stage, width, mode, r["process"], order)
        assert key not in data
        assert int(r["exact"]) == 32 * width * (260 if stage == "down" else 2048)
        data[key] = us = float(r["median_us"])
        assert math.isfinite(us) and us > 0
    samples = [(p, i) for p in "ab" for i in (0, 1)]
    assert len(data) == len(samples) * sum(sum(n.values()) for n in MODES.values())
    print("stage width choice control_us choice_us best_other_us min_gain_pct")
    cost = {}
    for stage, widths in MODES.items():
        for width, n in widths.items():
            choice = 0 if stage == "down" else PICKS[width]
            times = [[data[stage, width, mode, p, i] for p, i in samples] for mode in range(n)]
            a, b = times[0], times[choice]
            gain = min(1-y/x for x, y in zip(a, b))
            assert gain >= 0
            other = min(mean(t) for i, t in enumerate(times) if i != choice)
            print(stage, width, choice, *(round(v, 3) for v in (mean(a), mean(b), other, gain*100)))
            if stage == "mix":
                cost[width] = (78 if width == 1 else 80) * (mean(a)-mean(b))
    with (B / "v47-session-widths.csv").open() as f:
        rows = list(csv.DictReader(f))
    for label in BASE + AGENT[:1]:
        counts = [r for r in rows if r["label"] == label]
        assert len(counts) == 6
        saved = sum(int(r["rounds"])*cost[int(r["width"])] for r in counts)
        print(label, "estimated saving from isolated timings only", round(saved/1000, 3), "ms")


def validate(labels, agent=False):
    from compare16 import process, signatures
    from compare18 import compare
    from check45 import validate_ranks

    validate_ranks()
    compare(labels, agent, ("--mix-rows",), draft_rows={k: 24576 for k in labels})
    reference = None
    for label in labels:
        folder, meta = process(label)
        args = meta["args"][1:]
        on = label in LIVE + SAVED[1:3] + AGENT[1:]
        if on or label in SAVED:
            assert meta["sha256"] == process(SAVED[0])[1]["sha256"]
        assert args.count("--ple-rows") == 1 and signatures(folder, "ple_rows=") == ["ple_rows=1"]
        assert args.count("--mix-rows") == int(on)
        assert signatures(folder, "mix_rows=") == (["mix_rows=1"] if on else [])
        assert signatures(folder, "rotate_state=") == ["rotate_state=1 delta_bank_bytes=62914560"]
        assert signatures(folder, "source_ranks=") == ["source_ranks=22727"]
        assert args[args.index("--source-ranks")+1] == "benchmarks/python314.ids"
        info, = signatures(folder, "diagnostic=")
        assert info.endswith(" vocab=24576 target_vocab=248320")
        assert ("--future-kv" in args) == (label not in SAVED)
        if on:
            args.remove("--mix-rows")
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
        compare_turns(*labels, LIVE[0], "mix_rows")
    print("Matched full vocabulary, settings, output IDs, exact work and cache requests")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    task = sys.argv[1:]
    if task == ["screen"]:
        screen()
    elif task in ([], ["saved"]):
        if task:
            check46.saved(SAVED, "v48-saved.csv", validate)
        check46.report(SAVED, "v48-saved.csv", "mix", "v47")
    elif task == ["fixed"]:
        validate(BASE + LIVE)
    elif task == ["agent"]:
        validate(AGENT, True)
    elif task == ["prefill"]:
        from check45 import prefill
        prefill(BASE + LIVE)
    elif task == ["budget"]:
        from budget45 import report
        report(("v47", "ple"), ("v48", "mix"))
    elif task in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if task == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("unknown audit")
