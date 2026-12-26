"""Compare graph construction during relocation with first-use construction."""
import csv
from statistics import mean
import sys

from check50 import export_saved, report_saved
from check51 import B, validate_runs

ARMS = ("control", "prime-late", "prime-early")
SAVED = ["v52-" + tag for tag in [*ARMS, *(s + "2" for s in reversed(ARMS))]]
BASE = ["v4-v51-live-journal-" + s for s in "ab"]
LIVE = ["v4-v52-live-prime-" + s for s in "ab"]
AGENT = ["agent51-cache-journal", "agent52-cache-prime"]
CSV = B / "v52-saved.csv"
FIRST = B / "v52-latency.csv"


def validate(labels, agent=False):
    validate_runs(labels, agent, SAVED, LIVE, AGENT, 52)


def timing(label):
    from compare16 import process, signatures
    root, meta = process(label)
    rows = list(csv.DictReader((root / "timings.csv").open()))
    def fields(prefix):
        line, = signatures(root, prefix)
        return dict(pair.split("=") for pair in line.split() if "=" in pair)
    bank = fields("bank_init ")
    diagnostic = fields("diagnostic=")
    setup = fields("prime_graphs=") if "prime" in label else {}
    first = rows[0]
    # Time from request start through the final visible token. Includes
    # prefill (if fresh), the full decode transition and first-token delay.
    ticks = list(map(float, signatures(root, "visible_ms ")[0].split()[1:]))
    assert len(ticks) == 380 and all(a <= b for a,b in zip(ticks, ticks[1:]))
    milestones = {f"token_{n}_ms": ticks[n-1] for n in (2, 8, 16, 32, 64, 128, 256)}
    ttft = float(first["ttft_ms"])
    stream = float(first["visible_ms"])
    assert abs(ticks[0]-ttft) < .001 and abs(ticks[-1]-ttft-stream) < .001
    assert int(first["visible"]) == 380 and int(first["seed"]) == 16
    pre = float(fields("prefill_ms=")["prefill_ms"]) if "--fresh" in meta["args"] else 0.
    return dict(label=label, load_ms=diagnostic["load_ms"], prefill_ms=pre,
                placement_ms=bank["ms"], prime_draft_ms=setup.get("draft_ms", ""),
                prime_target_ms=setup.get("target_ms", ""), ttft_ms=ttft, stream_ms=stream,
                finish_ms=round(ttft+stream, 6), after_prefill_ms=round(ttft+stream-pre, 6),
                process_s=meta["wall"], **milestones, sha256=meta["sha256"])


def latency(labels, path):
    rows = [timing(k) for k in labels]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summary(labels, path):
    rows = list(csv.DictReader(path.open()))
    assert [r["label"] for r in rows] == labels
    for row in rows:
        assert abs(float(row["ttft_ms"]) + float(row["stream_ms"])-float(row["finish_ms"])) < .001
        assert abs(float(row["prefill_ms"])+float(row["after_prefill_ms"])-float(row["finish_ms"])) < .001
        assert ("prime" in row["label"]) == bool(row["prime_target_ms"])
        marks = ["ttft_ms", *(k for k in row if k.startswith("token_")), "finish_ms"]
        assert all(float(row[x]) <= float(row[y]) for x,y in zip(marks, marks[1:]))
    for arm in (ARMS if labels == SAVED else ("v51-live", "v52-live")):
        part = [r for r in rows if arm in r["label"]]
        assert len(part) == 2 and len({r["sha256"] for r in part}) == 1
        print(arm, *(key+"="+str(round(mean(float(r[key]) for r in part), 4))
              for key in ("placement_ms", "ttft_ms", "token_2_ms", "token_64_ms", "stream_ms",
                          "finish_ms", "after_prefill_ms", "process_s")))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    task = sys.argv[1:]
    if task in ([], ["saved"]):
        if task:
            validate(["v51-journal", "v52-prime-check", *SAVED])
            export_saved(CSV, SAVED)
            latency(SAVED, FIRST)
        report_saved(CSV, SAVED, ARMS, "v51")
        summary(SAVED, FIRST)
    elif task == ["fixed"]:
        validate(BASE + LIVE)
        path = B / "v52-fresh.csv"
        latency(BASE + LIVE, path)
        summary(BASE + LIVE, path)
    elif task == ["agent"]:
        validate(AGENT, True)
    elif task == ["pacing"]:
        from pacing47 import export
        validate(BASE + LIVE)
        validate(AGENT, True)
        export(LIVE + AGENT[1:], B / "v52-pacing.csv")
    elif task == ["prefill"]:
        from check45 import prefill
        prefill(BASE + LIVE)
    elif task in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if task == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("unknown audit")
