"""Audit the DeltaNet journal against an otherwise identical v50 schedule."""
import sys
from check46 import B, FIELDS
from check50 import export_saved, report_saved

ARMS = ("base", "journal")
SAVED = ["v51-" + tag for tag in [*ARMS, *(s + "2" for s in reversed(ARMS))]]
BASE = ["v4-v50-live-pipeline-" + s for s in "ab"]
LIVE = ["v4-v51-live-journal-" + s for s in "ab"]
AGENT = ["agent50-cache-pipeline", "agent51-cache-journal"]
CSV = B / "v51-saved.csv"


def validate(labels, agent=False):
    from compare16 import process, signatures
    from compare18 import compare
    from check45 import validate_ranks
    validate_ranks()
    compare(labels, agent, ("--direct-journal",), draft_rows={k: 24576 for k in labels})
    binary = process(SAVED[0])[1]["sha256"]
    ref = None
    for label in labels:
        root, meta = process(label)
        args = meta["args"][1:]
        if label.startswith(("v51-", "v4-v51-", "agent51-")):
            assert meta["sha256"] == binary
        active = "journal" in label
        assert args.count("--direct-journal") == int(active)
        assert signatures(root, "direct_journal=") == (["direct_journal=1"] if active else [])
        assert signatures(root, "queue_replay=") == ["queue_replay=1"]
        assert signatures(root, "lane_selector=") == ["lane_selector=1 check=0"]
        assert "--check-list" not in args and "--check-selector" not in args
        assert args[args.index("--width-ms")+1] == "8,9.5,11,12.5,15.5,18.5"
        assert args[args.index("--marginal-rate")+1] == "250"
        info, = signatures(root, "diagnostic=")
        assert info.endswith(" vocab=24576 target_vocab=248320")
        if agent:
            args[args.index("--agent-session")+1] = "history"
        args = [k for k in args if k != "--direct-journal"]
        parts = [dict(item.split("=") for item in line.split()) for line in signatures(root, "run=")]
        work = [[r[k] for k in FIELDS[:7] + ["fallbacks"]] for r in parts]
        calls = signatures(root, ("bank_steps=", "kv_misses=", "expert_cache ", "widths_123468 ", "agent_done="))
        if ref is None:
            ref = args, work, calls
        assert ref == (args, work, calls), label
    if agent:
        from check39 import compare_turns
        compare_turns(*AGENT, LIVE[0], "direct_journal")
    print("Matched schedules, rollbacks, cache requests and all sampled output")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    task = sys.argv[1:]
    if task in ([], ["saved"]):
        if task:
            validate(["v50-both", *SAVED])
            export_saved(CSV, SAVED)
        report_saved(CSV, SAVED, ARMS, "v50")
    elif task == ["fixed"]:
        validate(BASE + LIVE)
    elif task == ["agent"]:
        validate(AGENT, True)
    elif task == ["pacing"]:
        from pacing47 import export
        validate(BASE + LIVE)
        validate(AGENT, True)
        export(LIVE + AGENT[1:], B / "v51-pacing.csv")
    elif task == ["prefill"]:
        from check45 import prefill
        prefill(BASE + LIVE)
    elif task in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if task == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("unknown audit")
