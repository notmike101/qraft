"""Bound the overlap of target rollback and draft kernels on the measured adaptive path."""
from collections import Counter
import csv
from pathlib import Path
import sqlite3
import sys

from trace49 import capture

OUT = Path("benchmarks/v50-overlap.csv")


def extract(tag, label):
    # Validates the process image, arguments, widths and proposal table.
    rows = capture(tag, label)
    db = sqlite3.connect(Path("profiles", tag + ".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        kernels = list(db.execute("""SELECT start,end,streamId,s.value,k.gridY,k.graphId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY start"""))
    finally:
        db.close()

    def select(name):
        return [k for k in kernels if k[3] == name]

    assert [k[4] for k in select("candidates")] == [3, 8, 4, 1]
    assert len(select("pool")) == 10
    end_verify = select("candidates")[1][1]
    begin_verify = select("expand")[2][0]
    replay_graph, = {k[5] for k in select("pool")}
    replay = [k for k in kernels if k[5] == replay_graph]
    assert Counter(k[3] for k in replay) == {"convolution": 31, "prepare": 30, "bankDelta": 30, "pool": 10}
    stream, = {k[2] for k in replay}
    assert stream == select("candidates")[1][2] == select("expand")[2][2]
    assert end_verify <= replay[0][0] < replay[-1][1] <= begin_verify
    draft_stream = select("embed")[2][2]
    assert draft_stream != stream
    window = [k for k in kernels if end_verify <= k[0] < begin_verify and k[2] == draft_stream]
    boundary = window.index(select("embed")[2])
    publish, draft = window[:boundary], window[boundary:]
    assert publish[0][3] == "stageAccepted" and publish[-1][3] == "publishAccepted"
    assert draft[-1][3] == "mergeRuns" and draft[-1][1] <= begin_verify
    assert len([k for k in publish if k[3] == "publishAccepted"]) == 5

    # Adjacent profiler intervals can overlap by a few hundred ns even
    # within a stream. Charge their union and split at the next embedding.
    def merged(part, limit):
        spans = []
        for begin, end, *_ in part:
            assert begin < end and begin < limit
            end = min(end, limit)
            if spans and begin <= spans[-1][1]:
                spans[-1] = spans[-1][0], max(end, spans[-1][1])
            else:
                spans.append((begin, end))
        return spans

    active = merged(replay, begin_verify)
    assert active[-1][1] == max(k[1] for k in replay)

    def overlap(part, limit):
        return sum(max(0, min(a[1], b[1]) - max(a[0], b[0])) for a in active for b in merged(part, limit))

    return dict(label=label, binary_sha256=rows[0][-1], widths="3 8 4 1", kernels=len(kernels),
                replay_calls=len(replay), replay_ns=sum(b-a for a, b in active),
                publish_overlap_ns=overlap(publish, draft[0][0]),
                next_draft_overlap_ns=overlap(draft, begin_verify),
                replay_end_to_embed_ns=draft[0][0]-active[-1][1],
                replay_end_to_target_ns=begin_verify-active[-1][1])


def export():
    rows = [extract("v50-"+tag+"-trace", "v50-"+tag) for tag in ("base", "both")]
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report():
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    with Path("benchmarks/v50-saved.csv").open() as f:
        binaries = {r["executable_sha256"] for r in csv.DictReader(f)}
    assert [r["label"] for r in rows] == ["v50-base", "v50-both"] and len(binaries) == 1
    for row in rows:
        assert row["binary_sha256"] in binaries and row["widths"] == "3 8 4 1"
        assert int(row["kernels"]) > 4000 and int(row["replay_calls"]) == 101
        assert int(row["replay_end_to_target_ns"]) >= 0
        publish, draft = int(row["publish_overlap_ns"]), int(row["next_draft_overlap_ns"])
        assert min(publish, draft) >= 0 and publish + draft <= int(row["replay_ns"])
        print(row["label"], "replay, publish overlap, next draft overlap, gap to embedding in us",
              int(row["replay_ns"])/1000, publish/1000, draft/1000, int(row["replay_end_to_embed_ns"])/1000)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:]:
        raise SystemExit("use no arguments or export")
    report()
