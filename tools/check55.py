"""Validate fresh and agent DFlash2 comparisons against the unchanged full target."""
import csv
import json
import sys

from check45 import B, prefill, validate as check_tables, validate_ranks
from compare16 import process, signatures
from rows55 import EXE

BASE = ["v4-v54-live-split-" + t for t in "ab"]
LIVE = ["v4-v55-live-source-" + t for t in "ab"]
AGENT = ["agent54-cache-split", "agent54-cache-source26"]


def validate(labels):
    agent = labels == AGENT
    assert agent or labels == BASE + LIVE
    validate_ranks()
    controls = [AGENT[0]] if agent else BASE
    check_tables({tag: ("rank", 24576 if tag in controls else 26624) for tag in labels}, agent)
    for label in labels:
        root, meta = process(label)
        assert meta["sha256"] == EXE and meta["args"].count("--split-pages") == 1
        assert not {"--profile", "--profile-reply", "--launch-clock"}.intersection(meta["args"])
        assert signatures(root, "split_pages=") == ["split_pages=1 slots=96000 bytes=786432000"]
        if not agent:
            assert "--fresh" in meta["args"]
            version = "v54" if label in controls else "v55"
            assert meta["args"][1:] == json.loads((B / f"{version}-args.json").read_bytes()), label
            assert signatures(root, "widths_123468 ") == signatures(
                process("v55-code24" if label in controls else "v55-code26")[0], "widths_123468 ")
    if agent:
        old, _ = process(AGENT[0])
        root, _ = process(AGENT[1])
        report = json.loads((root/"agent.json").read_bytes())
        assert report["input_tokens"] == 192574 and report["source_files"] == 74
        assert report["draft_rows"] == 26624 and report["code_vocab"] and report["source_ranks"]
        with (root/"turns.csv").open() as f, (old/"turns.csv").open() as g:
            current, reference = list(csv.DictReader(f)), list(csv.DictReader(g))
            assert [int(r["turn"]) for r in current] == list(range(4))
            assert int(current[-1]["occupied"]) == 199194
            for a, b in zip(current, reference, strict=True):
                assert all(a[k] == b[k] for k in "turn task passed input added cached occupied visible eos".split())
    else:
        for key in ("widths_123468 ", "bank_steps=", "kv_misses=", "expert_cache "):
            assert signatures(process(LIVE[0])[0], key) == signatures(process(LIVE[1])[0], key)


def validate_agent():
    validate(AGENT)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:] == ["fixed"]:
        validate(BASE + LIVE)
    elif sys.argv[1:] == ["agent"]:
        validate_agent()
    elif sys.argv[1:] == ["pacing"]:
        from pacing47 import export
        validate(BASE + LIVE)
        validate_agent()
        export(LIVE + AGENT[1:], B / "v55-pacing.csv")
    elif sys.argv[1:] == ["prefill"]:
        prefill(BASE + LIVE)
    elif sys.argv[1:] in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if sys.argv[1:] == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("specify fixed, agent, pacing, prefill, fixed-widths or sessions with local archives")
