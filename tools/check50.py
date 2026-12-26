"""Validate the 150K CPU scoring and target replay experiments against v49."""
import csv
import hashlib
import json
import sys

from check46 import B, FIELDS

ARMS = ("base", "queue", "simd", "both")
SAVED = ["v50-" + tag for tag in [*ARMS, *(s + "2" for s in reversed(ARMS))]]
BASE = ["v4-v49-live-linear-" + s for s in "ab"]
LIVE = ["v4-v50-live-pipeline-" + s for s in "ab"]
AGENT = ["agent48-cache-linear", "agent50-cache-pipeline"]
FLAGS = ("--queue-replay", "--lane-selector")
SCORES = "compared_selector_scores="
CANDIDATES = "verified_candidates="
CSV = B / "v50-saved.csv"


def validate(labels, agent=False):
    from compare16 import process, signatures
    from compare18 import compare
    from check45 import validate_ranks
    validate_ranks()
    compare(labels, agent, (*FLAGS, "--check-selector", "--check-list"),
            draft_rows={k: 24576 for k in labels})
    binary = process(SAVED[0])[1]["sha256"]
    ref = None
    for label in labels:
        root, meta = process(label)
        args = meta["args"][1:]
        if label.startswith(("v50-", "v4-v50-", "agent50-")):
            assert meta["sha256"] == binary
        check = label == "v50-check"
        both = check or "both" in label or "pipeline" in label
        queue, simd = both or "queue" in label, both or "simd" in label
        assert args.count("--queue-replay") == int(queue)
        assert args.count("--lane-selector") == int(simd and not check)
        assert args.count("--check-list") == args.count("--check-selector") == int(check)
        assert signatures(root, "queue_replay=") == (["queue_replay=1"] if queue else [])
        assert signatures(root, "lane_selector=") == ([f"lane_selector=1 check={int(check)}"] if simd else [])
        for flag, value in (("--width-ms", "8,9.5,11,12.5,15.5,18.5"), ("--marginal-rate", "250"),
                            ("--source-ranks", "benchmarks/python314.ids")):
            assert args.count(flag) == 1 and args[args.index(flag)+1] == value
        info, = signatures(root, "diagnostic=")
        assert info.endswith(" vocab=24576 target_vocab=248320")
        if agent:
            args[args.index("--agent-session")+1] = "history"
        args = [k for k in args if k not in (*FLAGS, "--check-list", "--check-selector")]
        parts = [dict(item.split("=") for item in line.split()) for line in signatures(root, "run=")]
        work = [[r[k] for k in FIELDS[:7] + ["fallbacks"]] for r in parts]
        calls = signatures(root, ("bank_steps=", "kv_misses=", "expert_cache ", "widths_123468 ", "agent_done="))
        if ref is None:
            ref = args, work, calls
        assert ref == (args, work, calls), label
        if check:
            scores = [int(s[len(SCORES):]) for s in signatures(root, SCORES)]
            candidates = [int(s[len(CANDIDATES):]) for s in signatures(root, CANDIDATES)]
            count = 0
            for score, n, row in zip(scores, candidates, parts, strict=True):
                count += 7 * 16 * int(row["rounds"])
                assert score == count
                assert n == (int(row["rounds"]) + int(row["proposals"])) * 485 * 4
            print("Bitwise checks", count, "draft scores and", sum(candidates), "target candidates")
            assert count == 58016 and sum(candidates) == 4725840
    if agent:
        from check39 import compare_turns
        compare_turns(*AGENT, LIVE[0], "queue_replay")
        assert json.loads((process(AGENT[1])[0] / "agent.json").read_bytes())["lane_selector"]
    print("Matched schedules, rollbacks, cache requests and all sampled output")


def export():
    validate(["v49-linear", "v50-check", *SAVED])
    export_saved(CSV, SAVED)


def export_saved(path, saved):
    from compare16 import process, signatures
    from trace49 import clocks
    data = []
    for label in saved:
        root, meta = process(label)
        clock = clocks(label)
        with (root / "timings.csv").open() as f:
            for row, ids in zip(csv.DictReader(f), signatures(root, "generated_ids "), strict=True):
                h = hashlib.sha256(" ".join(ids.split()[1:]).encode()).hexdigest()
                data.append(dict(label=label, **row, sm_mhz=clock[5], output_ids_sha256=h,
                                 executable_sha256=meta["sha256"]))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def report_saved(path, saved, arms, reference):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    with (B / "coding150k.csv").open() as f:
        ref = [r for r in csv.DictReader(f) if r["build"] == reference and r["start"] == "A"]
    assert len(ref) == 6 and len(rows) == 6 * len(saved) and len({r["executable_sha256"] for r in rows}) == 1
    phases = ("draft_ms", "verify_ms", "sample_ms", "rollback_ms", "commit_ms")
    for i, r in enumerate(rows):
        j = i % 6
        assert r["label"] == saved[i // 6] and int(r["seed"]) == 16 + j
        assert all(r[k] == rows[j][k] for k in FIELDS + ["bank_steps", "kv_misses", "fallbacks"])
        assert all(r[k] == ref[j][k] for k in FIELDS[:6] + ["output_ids_sha256", "kv_link_bytes"])
        assert int(r["free"]) >= 640 * 2**20 and int(r["fallbacks"]) == 0
        assert abs(float(r["gen_tps"])*float(r["visible_ms"])/1000 - (int(r["visible"])-1)) < .001
    print("label pooled_tps minimum sm_MHz", *phases, "draft+commit_ms")
    for label in saved + list(arms):
        group = [r for r in rows if r["label"] == label or r["label"][4:].rstrip("2") == label]
        n = 1 if label in saved else 2
        assert len(group) == 6*n and sum(int(r["rounds"]) for r in group) == 518*n
        costs = [sum(float(r[k])*int(r["rounds"]) for r in group)/(518*n) for k in phases]
        print(label, round(2125000*n/sum(float(r["visible_ms"]) for r in group), 3),
              round(min(float(r["gen_tps"]) for r in group), 3),
              sum(float(r["sm_mhz"]) for r in group)/len(group),
              *(round(x, 4) for x in costs), round(costs[0]+costs[4], 4))


def report():
    report_saved(CSV, SAVED, ARMS, "v49")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    task = sys.argv[1:]
    if task in ([], ["saved"]):
        if task:
            export()
        report()
    elif task == ["fixed"]:
        validate(BASE + LIVE)
    elif task == ["agent"]:
        validate(AGENT, True)
    elif task == ["pacing"]:
        from pacing47 import export as intervals
        validate(BASE + LIVE)
        validate(AGENT, True)
        intervals(LIVE + AGENT[1:], B / "v50-pacing.csv")
    elif task == ["prefill"]:
        from check45 import prefill
        prefill(BASE + LIVE)
    elif task in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if task == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("unknown audit")
