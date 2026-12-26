"""Audit whole-reply and rolling 64-interval rates without CUDA or model text."""
import csv
from decimal import Decimal
from pathlib import Path
from statistics import median, quantiles
import sys

from check47 import AGENT, BASE, LIVE

B = Path("benchmarks")
FILE = B / "v47-pacing.csv"
SPAN = 64


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def export(labels=None, path=FILE):
    from compare16 import process, signatures
    rows = []
    for label in (BASE + LIVE + AGENT if labels is None else labels):
        folder, _ = process(label)
        for i, line in enumerate(signatures(folder, "visible_ms ")):
            # Preserve the recorded values exactly and reject lossy encoding.
            ticks = [Decimal(s)*10000 for s in line.split()[1:]]
            assert all(v == int(v) for v in ticks)
            stamps = list(map(int, ticks))
            deltas = [b-a for a, b in zip(stamps, stamps[1:])]
            rows.append((label, i, " ".join(map(str, deltas))))
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("label", "reply", "gaps_100ns"))
        w.writerows(rows)


def windows(gaps):
    # Endpoints are 64 intervals apart. Never cross a reply boundary.
    duration = sum(gaps[:SPAN])
    yield 1e7 * SPAN / duration
    for i in range(SPAN, len(gaps)):
        duration += gaps[i] - gaps[i-SPAN]
        yield 1e7 * SPAN / duration


def report(samples=None, previous="v46", current="v47", base=BASE, live=LIVE, agents=AGENT):
    fixed = read(B / "coding150k.csv")
    sessions = read(B / "sessions.csv")
    if samples is None:
        samples = read(FILE)
    assert len(samples) == 32
    print("case intervals pooled_tps worst_gap_ms gaps_gt20ms gaps_lt100us windows min p05 median pct_ge300")
    for name, labels in ((previous, base), (current, live), (agents[0], agents[:1]), (agents[1], agents[1:])):
        all_gaps, rates = [], []
        agent = name in agents
        for i, label in enumerate(labels):
            if agent:
                ref = [r for r in sessions if r["session"] == name]
            else:
                ref = [r for r in fixed if r["build"] == name and r["start"] == "AB"[i]]
            part = [r for r in samples if r["label"] == label]
            assert len(part) == (4 if agent else 6)
            for j, (r, src) in enumerate(zip(part, ref, strict=True)):
                assert int(r["reply"]) == j
                assert int(src["turn" if agent else "seed"]) == (j if agent else 16 + j)
                gaps = list(map(int, r["gaps_100ns"].split()))
                assert min(gaps) >= 0 and len(gaps) == int(src["visible"])-1
                ms = (float(src["last_ms"])-float(src["ttft_ms"]) if agent else float(src["stream_ms"]))
                assert abs(sum(gaps)/1e4 - ms) < .00011
                assert abs(len(gaps)*1e7/sum(gaps) - float(src["visible_tps"])) < .001
                if not agent:
                    p95 = quantiles(gaps, n=20, method="inclusive")[18]/1e4
                    assert abs(p95-float(src["gap_p95_ms"])) < .00011
                else:
                    assert abs(max(gaps)/1e4 - float(src["max_gap_ms"])) < .00011
                all_gaps.extend(gaps)
                rates.extend(windows(gaps))
        assert len(all_gaps) == (4511 if agent else 4250)
        assert len(rates) == len(all_gaps) - (SPAN-1)*(4 if agent else 12)
        print(name, len(all_gaps), round(len(all_gaps)*1e7/sum(all_gaps), 4), max(all_gaps)/1e4,
              sum(d>200000 for d in all_gaps), sum(d<1000 for d in all_gaps), len(rates),
              round(min(rates), 2), round(quantiles(rates, n=20, method="inclusive")[0], 2),
              round(median(rates), 2), round(100*sum(v>=300 for v in rates)/len(rates), 2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["--export"]:
        export()
    elif sys.argv[1:]:
        raise SystemExit("use --export only with the local raw logs")
    report()
