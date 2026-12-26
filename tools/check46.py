"""Compare exact speculative work, state snapshots and actual prefill staging."""
import csv
import hashlib
import json
from pathlib import Path
import sys

BASE = ["v4-v45-live-source-" + s for s in "ab"]
LIVE = ["v4-v46-live-banks-" + s for s in "ab"]
AGENT = ["agent45-cache-source", "agent46-cache-banks"]
SAVED = ["v46-" + s for s in ("base", "rotate", "rotate2", "base2")]
B = Path("benchmarks")
FIELDS = "seed visible eos rounds proposals accepted rollbacks misses link_bytes kv_link_bytes".split()


def validate(labels, agent=False):
    from compare16 import process, signatures
    from compare18 import compare
    from check45 import validate_ranks

    validate_ranks()
    compare(labels, agent, ("--rotate-state", "--future-kv"), draft_rows={k: 24576 for k in labels})
    binary = process(SAVED[0])[1]["sha256"]
    ref = None
    for label in labels:
        folder, meta = process(label)
        args = meta["args"][1:]
        assert "--source-ranks" in args and args[args.index("--source-ranks")+1] == "benchmarks/python314.ids"
        assert signatures(folder, "source_ranks=") == ["source_ranks=22727"]
        assert signatures(folder, "code_rows=") == ["code_rows=24576"]
        info, = signatures(folder, "diagnostic=")
        assert info.endswith(" vocab=24576 target_vocab=248320")
        staged = label in LIVE or label == AGENT[1]
        rotating = "rotate" in label or staged
        if staged or label in SAVED:
            assert meta["sha256"] == binary
        assert args.count("--rotate-state") == int(rotating)
        assert args.count("--future-kv") == int(staged)
        assert signatures(folder, "rotate_state=") == (["rotate_state=1 delta_bank_bytes=62914560"]
                                                        if rotating else [])
        assert bool(signatures(folder, "future_sweep ")) == staged
        if agent:
            args[args.index("--agent-session")+1] = "history"
        for flag in ("--rotate-state", "--future-kv"):
            if flag in args:
                args.remove(flag)
        # No change to predictions, rollbacks, expert and KV requests is expected.
        parts = [dict(item.split("=") for item in line.split()) for line in signatures(folder, "run=")]
        work = [[r[k] for k in FIELDS[:7]] for r in parts]
        calls = signatures(folder, ("bank_steps=", "kv_misses=", "expert_cache ", "widths_123468 ", "agent_done="))
        if ref is None:
            ref = args, work, calls
        assert ref == (args, work, calls), label
    if agent:
        from check39 import compare_turns
        compare_turns(*labels, LIVE[0], "rotate_state", log_mode=("cold_gate", "2"))
        assert json.loads((process(AGENT[1])[0] / "agent.json").read_text())["future_kv"]
    print("Matched full vocabulary, sampling, outputs, rounds, rollbacks and requests")


def saved(labels=SAVED, filename="v46-saved.csv", audit=validate):
    from compare16 import process, signatures
    audit(labels)
    rows = []
    for label in labels:
        folder, meta = process(label)
        with (folder / "timings.csv").open() as f:
            for r, ids, widths in zip(csv.DictReader(f), signatures(folder, "generated_ids "),
                                      signatures(folder, "widths_123468 "), strict=True):
                assert sum(map(int, widths.split()[1:])) == int(r["rounds"])
                h = hashlib.sha256(" ".join(ids.split()[1:]).encode()).hexdigest()
                rows.append(dict(label=label, **{k: r[k] for k in FIELDS}, scalar=widths.split()[1],
                                 **{k: r[k] for k in ("visible_ms", "draft_ms", "verify_ms", "free")},
                                 output_ids_sha256=h, executable_sha256=meta["sha256"]))
    with (B / filename).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report(labels=SAVED, filename="v46-saved.csv", candidate="rotate", control="v45"):
    from check45 import validate_ranks
    validate_ranks()
    with (B / "coding150k.csv").open() as f:
        ref = {r["seed"]: r for r in csv.DictReader(f) if r["build"] == control and r["start"] == "A"}
    with (B / filename).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24 and len(ref) == 6 and len({r["executable_sha256"] for r in rows}) == 1
    print("label pooled_tps low_tps draft_ms/round verify_ms/round snapshots restores")
    for i, label in enumerate(labels):
        batch = rows[6*i:6*i+6]
        for j, r in enumerate(batch):
            assert r["label"] == label and int(r["seed"]) == 16 + j
            assert float(r["visible_ms"]) > 0 and int(r["free"]) >= 640 * 2**20
            assert all(r[k] == rows[j][k] for k in FIELDS + ["scalar"])
            assert all(r[k] == ref[r["seed"]][k] for k in FIELDS[:6] + ["output_ids_sha256"])
        def total(k):
            return sum(int(r[k]) for r in batch)
        def cost(k):
            return round(sum(float(r[k]) * int(r["rounds"]) for r in batch) / total("rounds"), 4)
        assert total("visible") == 2131 and total("rounds") == 544 and total("accepted") == 1587
        low = min(1000 * (int(r["visible"])-1) / float(r["visible_ms"]) for r in batch)
        print(label, round(2125000/sum(float(r["visible_ms"]) for r in batch), 3), round(low, 3),
              cost("draft_ms"), cost("verify_ms"), total("rounds")-total("scalar"), total("rollbacks"))
    for label in ("base", candidate):
        ms = sum(float(r["visible_ms"]) for r in rows if label in r["label"])
        print(label, "pooled across both orders", 4250000/ms)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    task = sys.argv[1:] or ["report"]
    if task == ["saved"]:
        saved()
        report()
    elif task == ["report"]:
        report()
    elif task == ["budget"]:
        from budget45 import report as budget
        budget(("v45", "source"), ("v46", "banks"))
    elif task == ["fixed"]:
        validate(BASE + LIVE)
    elif task == ["agent"]:
        validate(AGENT, True)
    elif task == ["prefill"]:
        from check45 import prefill
        prefill(BASE + LIVE)
    elif task in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if task == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("unknown audit")
