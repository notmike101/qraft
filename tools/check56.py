"""Check that only the six prices changed between unprofiled v55 and v56 runs."""
import csv
import json
import sys

from check45 import B, prefill, validate_ranks
from compare16 import process, signatures
from compare18 import compare
from prices56 import PRICES, EXE, GRID, WCOL

BASE = ["v4-v55-live-source-" + t for t in "ab"]
LIVE = ["v4-v56-live-edge-" + t for t in "ab"]
AGENT = ["agent54-cache-source26", "agent54-cache-pricesedge"]


def validate(labels):
    agent = labels == AGENT
    assert agent or labels == BASE + LIVE
    validate_ranks()
    compare(labels, agent, draft_rows={label: 26624 for label in labels})
    if agent:
        reference = process(AGENT[0])[1]["args"][1:]
    else:
        reference = json.loads((B / "v55-args.json").read_bytes())
        with GRID.open() as f:
            planned = [r for r in csv.DictReader(f) if r["workload"] == "fixed"]
    for label in labels:
        rule = "edge" if label in LIVE + AGENT[1:] else "control"
        root, meta = process(label)
        args = meta["args"][1:]
        assert meta["sha256"] == EXE and args.count("--width-ms") == 1
        assert not {"--profile", "--profile-reply", "--launch-clock", "--audit-draws"}.intersection(args)
        expected = reference.copy()
        expected[expected.index("--width-ms") + 1] = PRICES[rule]
        if agent:
            expected[expected.index("--agent-session") + 1] = f"results\\{label}-inputs"
        assert args == expected, label
        assert signatures(root, "split_pages=") == ["split_pages=1 slots=96000 bytes=786432000"]
        assert signatures(root, "source_ranks=") == ["source_ranks=22727"]
        assert signatures(root, "diagnostic=")[0].endswith(" vocab=26624 target_vocab=248320")
        if not agent:
            assert "--fresh" in args
            hist = [line.split()[1:] for line in signatures(root, "widths_123468 ")]
            assert hist == [[r[k] for k in WCOL] for r in planned if r["rule"] == rule], label
    if agent:
        old, _ = process(AGENT[0])
        root, _ = process(AGENT[1])
        report = json.loads((root / "agent.json").read_bytes())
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
        for key in ("widths_123468 ", "bank_steps=", "kv_misses=", "expert_cache "):
            assert signatures(a[0], key) == signatures(b[0], key)


def validate_agent():
    validate(AGENT)


def published():
    """Recalculate from interval timestamps rather than trusting rounded TPS fields."""
    from pacing47 import read

    rows = read(B / "coding150k.csv")
    stamps = read(B / "v56-pacing.csv")
    fp = json.loads((B / "recordings.json").read_bytes())
    expected = json.loads((B / "v55-args.json").read_bytes())
    expected[expected.index("--width-ms") + 1] = PRICES["edge"]
    assert expected == json.loads((B / "v56-args.json").read_bytes())
    rates_from_gaps(rows, stamps, fp, LIVE, "v56", EXE)


def rates_from_gaps(rows, stamps, fp, labels, version, binary):
    from statistics import median

    origin = [r for r in rows if r["build"] == "v4-slim"]
    chosen = [r for r in rows if r["build"] == version]
    assert len(origin) == len(chosen) == 12
    controls = [k for k in fp if k.startswith("v4-slim-")]
    assert len(controls) == 2
    for key in ("prompt_ids_sha256", "stdout_sha256"):
        assert len({fp[k][key] for k in controls + labels}) == 1
    intervals, ticks, rates = 0, 0, []
    for i, (r, ref) in enumerate(zip(chosen, origin, strict=True)):
        run, reply = divmod(i, 6)
        label = labels[run]
        assert r["start"] == "AB"[run] and int(r["seed"]) == reply + 16
        assert all(r[k] == ref[k] for k in ("seed", "visible", "eos", "output_ids_sha256"))
        assert r["eos"] == "1" and int(r["prompt_tokens"]) == 150000
        assert int(r["cached"]) == (150000 if reply else 0)
        assert int(r["free"]) >= 640 * 2**20 and fp[label]["binary_sha256"] == binary
        record, = [s for s in stamps if s["label"] == label and int(s["reply"]) == reply]
        gaps = list(map(int, record["gaps_100ns"].split()))
        assert min(gaps) >= 0 and len(gaps) == int(r["visible"]) - 1
        assert abs(sum(gaps) / 10000 - float(r["stream_ms"])) < 1e-5
        intervals += len(gaps)
        ticks += sum(gaps)
        rates.append(len(gaps) * 1e7 / sum(gaps))
        assert abs(rates[-1] - float(r["visible_tps"])) < 1e-5
        if rates[-1] < 300:
            print(r["start"], r["seed"], round(rates[-1], 4), "short by ms",
                  round(sum(gaps) / 10000 - len(gaps) * 1000 / 300, 4))
    assert intervals == 4250
    base = 1000 * intervals / sum(float(r["stream_ms"]) for r in origin)
    assert abs(base - 152.67543035611448) < 1e-6
    pooled = intervals * 1e7 / ticks
    print("pooled, median, minimum, streams >=300", pooled, median(rates), min(rates), sum(r >= 300 for r in rates))
    passed = pooled >= max(305.351, base * 2) and min(rates) >= 300
    print("passes both rate requirements", passed)
    return passed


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
        export(LIVE + AGENT[1:], B / "v56-pacing.csv")
    elif sys.argv[1:] == ["prefill"]:
        prefill(BASE + LIVE)
    elif sys.argv[1:] in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if sys.argv[1:] == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("specify fixed, agent, pacing, prefill, fixed-widths or sessions with local archives")
