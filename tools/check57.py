"""Check activation layout trials against the same v56 schedule and target draws."""
import csv
import json
import sys

from check45 import B, prefill, validate_ranks
from compare16 import process, signatures
from compare18 import compare
from prices56 import EXE as OLD, GRID, WCOL

EXE = "99b717d6c6522286a5188feffdcf55c8eac193c1528d3269dca192c402a977a9"
FLAGS = ["--pack-mix", "--pack-output", "--warp-combine"]

BASE = ["v4-v56-live-edge-" + t for t in "ab"]
LIVE = ["v4-v57-live-packed-" + t for t in "ab"]
AGENT = ["agent54-cache-pricesedge", "agent57-cache-packed"]


def validate(labels):
    agent = labels == AGENT
    assert agent or labels == BASE + LIVE
    validate_ranks()
    compare(labels, agent, ignore=FLAGS, draft_rows={label: 26624 for label in labels})
    if agent:
        reference = process(AGENT[0])[1]["args"][1:]
    else:
        reference = json.loads((B / "v56-args.json").read_bytes())
        with GRID.open() as f:
            planned = [r for r in csv.DictReader(f) if r["workload"] == "fixed"]
    for label in labels:
        candidate = label in LIVE + AGENT[1:]
        root, meta = process(label)
        args = meta["args"][1:]
        assert meta["sha256"] == (EXE if candidate else OLD) and args.count("--width-ms") == 1
        assert not {"--profile", "--profile-reply", "--launch-clock", "--audit-draws"}.intersection(args)
        expected = reference.copy()
        if candidate:
            i = expected.index("--split-pages") + 1
            expected[i:i] = FLAGS
            assert signatures(root, "pack_mix=") == ["pack_mix=1 pack_output=1 warp_combine=1"]
        if agent:
            expected[expected.index("--agent-session") + 1] = f"results\\{label}-inputs"
        assert args == expected, label
        assert signatures(root, "split_pages=") == ["split_pages=1 slots=96000 bytes=786432000"]
        assert signatures(root, "source_ranks=") == ["source_ranks=22727"]
        assert signatures(root, "diagnostic=")[0].endswith(" vocab=26624 target_vocab=248320")
        if not agent:
            assert "--fresh" in args
            hist = [line.split()[1:] for line in signatures(root, "widths_123468 ")]
            assert hist == [[r[k] for k in WCOL] for r in planned if r["rule"] == "edge"], label
    if agent:
        old, _ = process(AGENT[0])
        root, _ = process(AGENT[1])
        report = json.loads((root / "agent.json").read_bytes())
        assert all(report[name] for name in ("pack_mix", "pack_output", "warp_combine"))
        assert report["input_tokens"] == 192574 and report["source_files"] == 74
        assert report["draft_rows"] == 26624 and report["code_vocab"] and report["source_ranks"]
        with (root / "turns.csv").open() as f, (old / "turns.csv").open() as g:
            current, baseline = list(csv.DictReader(f)), list(csv.DictReader(g))
        assert [int(r["turn"]) for r in current] == list(range(4))
        assert int(current[-1]["occupied"]) == 199194
        for a, b in zip(current, baseline, strict=True):
            assert all(a[k] == b[k] for k in "turn task passed input added cached occupied visible eos".split())
    else:
        a, b = (process(label) for label in LIVE)
        assert a[1]["pid"] != b[1]["pid"]
        prior, _ = process(BASE[0])
        for key in ("widths_123468 ", "bank_steps=", "kv_misses=", "expert_cache "):
            assert signatures(prior, key) == signatures(a[0], key) == signatures(b[0], key)


def validate_agent():
    validate(AGENT)


def published():
    """Recalculate from interval timestamps rather than trusting rounded TPS fields."""
    from pacing47 import read

    rows = read(B / "coding150k.csv")
    stamps = read(B / "v57-pacing.csv")
    fp = json.loads((B / "recordings.json").read_bytes())
    expected = json.loads((B / "v56-args.json").read_bytes())
    i = expected.index("--split-pages") + 1
    expected[i:i] = FLAGS
    assert expected == json.loads((B / "v57-args.json").read_bytes())
    from check56 import rates_from_gaps
    assert rates_from_gaps(rows, stamps, fp, LIVE, "v57", EXE)
    old = [r for r in rows if r["build"] == "v56"]
    new = [r for r in rows if r["build"] == "v57"]
    fields = ("seed", "start", "rounds", "accepted", "proposals", "misses", "link_bytes", "kv_link_bytes")
    for prev, cur in zip(old, new, strict=True):
        assert all(prev[k] == cur[k] for k in fields)
    turns = read(B / "sessions.csv")
    before, after = ([r for r in turns if r["session"] == name] for name in AGENT)
    assert len(before) == len(after) == 4
    fields = ("turn", "task", "input", "added", "cached", "occupied", "visible", "eos", "passed",
              "output_ids_sha256", "rounds", "proposed", "accepted", "expert_bytes", "kv_bytes")
    for prev, cur in zip(before, after, strict=True):
        assert all(prev[k] == cur[k] for k in fields)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if not sys.argv[1:]:
        published()
    elif sys.argv[1:] == ["fixed"]:
        validate(BASE + LIVE)
    elif sys.argv[1:] == ["agent"]:
        validate_agent()
    elif sys.argv[1:] == ["pacing"]:
        from pacing47 import export
        validate(BASE + LIVE)
        validate_agent()
        export(LIVE + AGENT[1:], B / "v57-pacing.csv")
    elif sys.argv[1:] == ["prefill"]:
        prefill(BASE + LIVE)
    elif sys.argv[1:] in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if sys.argv[1:] == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("specify fixed, agent, pacing, prefill, fixed-widths or sessions with local archives")
