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
    validate_runs(labels, agent, SAVED, LIVE, AGENT, 51)


def validate_runs(labels, agent, saved, live, sessions, version):
    flag = {51: "--direct-journal", 52: "--prime-graphs", 53: "--short-gate"}[version]
    ignored = (flag, "--check-list", "--check-selector", "--late-warmup")
    if version == 53:
        ignored += ("--vector-gate",)
    from compare16 import process, signatures
    from compare18 import compare
    from check45 import validate_ranks
    validate_ranks()
    compare(labels, agent, ignored, draft_rows={k: 24576 for k in labels})
    binary = process(saved[0])[1]["sha256"]
    ref = None
    for label in labels:
        root, meta = process(label)
        args = meta["args"][1:]
        if label.startswith((f"v{version}-", f"v4-v{version}-", f"agent{version}-")):
            assert meta["sha256"] == binary
        check = label in ("v52-prime-check", "v53-short-check", "v53-both-check")
        vector = version == 53 and "both" in label
        short = vector or (version == 53 and "short" in label)
        assert args.count("--vector-gate") == int(vector)
        assert signatures(root, "vector_gate=") == (["vector_gate=1"] if vector else [])
        assert args.count("--short-gate") == int(short)
        assert signatures(root, "short_gate=") == (["short_gate=1"] if short else [])
        direct = version >= 52 or "journal" in label
        prime = version == 53 or (version == 52 and ("prime" in label or check))
        assert args.count("--direct-journal") == int(direct)
        assert args.count("--prime-graphs") == int(prime)
        late = "prime-late" in label
        assert args.count("--late-warmup") == int(late)
        assert signatures(root, "late_warmup=") == ([f"late_warmup={int(late)}"] if prime else [])
        assert signatures(root, "direct_journal=") == (["direct_journal=1"] if direct else [])
        setups = signatures(root, "prime_graphs=")
        assert len(setups) == int(prime)
        if prime:
            assert setups[0].startswith("prime_graphs=6 ")
        assert signatures(root, "queue_replay=") == ["queue_replay=1"]
        assert signatures(root, "lane_selector=") == [f"lane_selector=1 check={int(check)}"]
        assert args.count("--check-selector") == args.count("--check-list") == int(check)
        if check:
            assert signatures(root, "compared_selector_scores=")[-1] == "compared_selector_scores=58016"
            assert sum(int(r.split("=")[1]) for r in signatures(root, "verified_candidates=")) == 4725840
        assert args[args.index("--width-ms")+1] == "8,9.5,11,12.5,15.5,18.5"
        assert args[args.index("--marginal-rate")+1] == "250"
        info, = signatures(root, "diagnostic=")
        assert info.endswith(" vocab=24576 target_vocab=248320")
        if agent:
            args[args.index("--agent-session")+1] = "history"
        args = [k for k in args if k not in ignored]
        parts = [dict(item.split("=") for item in line.split()) for line in signatures(root, "run=")]
        work = [[r[k] for k in FIELDS[:7] + ["fallbacks"]] for r in parts]
        calls = signatures(root, ("bank_steps=", "kv_misses=", "expert_cache ", "widths_123468 ", "agent_done="))
        if ref is None:
            ref = args, work, calls
        assert ref == (args, work, calls), label
    if agent:
        from check39 import compare_turns
        compare_turns(*sessions, live[0], flag[2:].replace("-", "_"), log_mode=("direct_journal", "1"))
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
