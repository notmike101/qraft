"""Offline diagnostic using archived v24 matches and measured v33 round costs.

The optimum can see future target outcomes. It is never part of inference.
"""
from collections import Counter
from contextlib import redirect_stdout
import io
from pathlib import Path
import sqlite3

from trace_groups import summarize

from compare16 import process, signatures
from draws24 import WIDTHS, estimate, read


def prices(labels):
    counts, duration, draft = Counter(), Counter(), Counter()
    for name in labels:
        folder, _ = process(name)
        phases = signatures(folder, "per_round_ms ")
        for line in signatures(folder, "width_cost "):
            fields = dict(item.split("=") for item in line.split()[1:])
            n = int(fields["rounds"])
            w = int(fields["width"])
            counts[w] += n
            duration[w] += float(fields["total_ms"])
            draft[w] += n * float(phases[int(fields["run"])].split()[1])
    assert set(counts) == set(WIDTHS)
    return ({w: duration[w] / counts[w] for w in WIDTHS},
            sum(draft.values()) / sum(counts.values()))


def minimum(sample, costs, reserve):
    # A capped final output has no subsequent verification. Otherwise the
    # last visible position still triggers the EOS check.
    end = len(sample) - int(len(sample) == reserve)
    best = [0.] * (end + 1)
    for pos in reversed(range(end)):
        matches = sample[pos][1]
        widths = WIDTHS if pos + 8 <= reserve else (1,)
        best[pos] = min(costs[w] + best[min(end, pos + min(w, matches + 1))]
                        for w in widths)
    return best[0]


def report(agent):
    labels = ["agent33-reduce"] if agent else ["v4-v33-live-reduce-" + x for x in "ab"]
    with redirect_stdout(io.StringIO()):
        samples, _ = read(agent)
    costs, draft = prices(labels)
    reserve = 1536 if agent else 512
    intervals = [len(s) - 1 for s in samples]
    current = [estimate(s, costs, reserve=reserve)["total"] for s in samples]
    print("agent" if agent else "fixed", "v33 mean ms by width",
          {w: round(costs[w], 4) for w in WIDTHS}, "mean draft ms", round(draft, 4))
    print("v24 decisions at v33 prices, modeled ms", round(sum(current), 2))
    for rate in range(150, 326, 25):
        predicted = [estimate(s, costs, rate=rate, reserve=reserve)["total"] for s in samples]
        print("causal repricing", rate, "time saved %",
              round(100 * (1 - sum(predicted) / sum(current)), 2), "per reply",
              [round(100 * (1 - t / b), 2) for t, b in zip(predicted, current)])
    for discount in (0., draft):
        c = {w: t - discount for w, t in costs.items()}
        assert min(c.values()) > 0
        times = [minimum(s, c, reserve) for s in samples]
        assert all(0 < t <= b + 1e-6 for t, b in zip(times, current, strict=True))
        print("unattainable lookahead, draft discount ms", round(discount, 4),
              "modeled ms", round(sum(times), 2),
              "time saved %", round(100 * (1 - sum(times) / sum(current)), 2),
              "modeled pooled intervals/s", round(1000 * sum(intervals) / sum(times), 2),
              "per reply", [round(1000 * n / t, 2) for n, t in zip(intervals, times)])


def launch_gaps(tag):
    # Match trace_groups' first-kernel to last-kernel span. Exclude
    # transfers and memsets even when they overlap another stream.
    with redirect_stdout(io.StringIO()):
        summarize(tag)
    path = (Path("profiles") / (tag + ".sqlite")).resolve()
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        start, end = db.execute(
            "SELECT MIN(start), MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
        work = list(db.execute("""
            SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL
            UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY
            UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET ORDER BY 1"""))
        launches = list(db.execute("""
            SELECT r.start,r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cudaGraphLaunch%'
            ORDER BY r.start"""))
    finally:
        db.close()
    assert len(launches) == 14
    assert all(a[1] <= b[0] for a,b in zip(launches, launches[1:]))
    cursor = start
    gaps = []
    for a,b in work:
        if a > cursor and cursor < end:
            gaps.append((cursor, min(end, a)))
        cursor = max(cursor, b)
    assert cursor >= end
    gap_time = sum(b-a for a,b in gaps)
    overlap = sum(max(0, min(b,y)-max(a,x)) for a,b in gaps for x,y in launches)
    long = [b-a for a,b in gaps if b-a >= 64000]
    assert 0 <= overlap <= gap_time <= end-start
    print(tag, "ms without recorded kernel/copy/memset", round(gap_time/1e6, 4),
          "gaps of at least 64 us", len(long), "total ms", round(sum(long)/1e6, 4),
          "all gap ms during graph launch API calls", round(overlap/1e6, 4))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    report(False)
    report(True)
    launch_gaps("v33-ref32")
    launch_gaps("v33-both32")
