"""Compare first visits to each target graph with later visits in the same reply."""
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

from check51 import B, LIVE, SAVED

OUT = B / "v51-first.csv"
WIDTHS = (1, 6, 3, 2, 8, 4)


def inspect(tag, arm="v51-journal", replies=1):
    from compare16 import process, signatures
    path = Path("profiles") / tag
    folder, meta = process(arm)
    stamp = json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    binary = Path(stamp["Path"])
    assert hashlib.sha256(binary.read_bytes()).hexdigest() == stamp["Hash"].lower() == meta["sha256"]
    assert json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig")) == [
        *meta["args"][1:], "--launch-clock", "--runs", str(replies)]
    db = sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        cmd, = db.execute("SELECT value FROM META_DATA_CAPTURE WHERE name='PROCESS_0:COMMAND'").fetchone()
        assert binary.name in cmd
        # Windows Nsight stores the child's console streams inside the report.
        raw, = db.execute("""SELECT s.value FROM ProcessStreams p JOIN StringIds s ON s.id=p.contentId
            WHERE s.value LIKE '%generated_ids %'""").fetchone()
        log = raw.splitlines()
        assert replies in (1, 2)
        assert [s for s in log if s.startswith("generated_ids ")] == signatures(folder, "generated_ids ")[:replies]
        schedule = [list(map(float, s.split()[1:])) for s in log if s.startswith("launch_us ")]
        assert len(schedule) == (94 if replies == 1 else 227)
        api = list(db.execute("""SELECT s.value, r.start, r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId ORDER BY r.start"""))
        assert db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0] > 0
        count = sum(sum(int(x) for x in row[3::2]) for row in schedule)
        assert db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE").fetchone()[0] == count
    finally:
        db.close()
    return schedule, api


def measured(label, plan, arm="v51-journal"):
    from compare16 import process, signatures
    from decimal import Decimal
    folder, meta = process(label)
    assert meta["sha256"] == process(arm)[1]["sha256"]
    raw = signatures(folder, "visible_ms ")[0].split()[1:]
    stamp = [int(Decimal(s)*10000) for s in raw]
    assert len(stamp) == sum(int(d["keep"]) for d in plan) == 380
    gaps = [y-x for x,y in zip(stamp, stamp[1:])]
    # Verify the full burst pattern before assigning visits to this diagnostic.
    offsets, pos = [], 0
    for d in plan:
        offsets.append(pos)
        pos += int(d["keep"])
    assert [i for i, d in enumerate(gaps) if d > 50000] == [i for i in offsets if i < len(gaps)]
    assert signatures(folder, "generated_ids ")[0] == signatures(process(arm)[0], "generated_ids ")[0]
    for width in WIDTHS:
        indices = [i for i, d in enumerate(plan) if int(d["width"]) == width and offsets[i] < len(gaps)]
        first = indices[0]
        yield dict(label=label, width=width, first_round=first, first_gap_ms=gaps[offsets[first]]/10000,
                   later_visits=len(indices)-1, later_median_ms=median(gaps[offsets[i]] for i in indices[1:])/10000)


def constructions(schedule, api):
    # The launch counter reports target, draft, publication and rollback.
    # Submission order is draft, target, optional rollback, then publication.
    launches = []
    for i, visit in enumerate(schedule):
        for name, idx in (("draft", 5), ("target", 3), ("rollback", 9), ("publish", 7)):
            assert visit[idx] in (0, 1)
            if visit[idx]:
                launches.append((i, name, int(visit[2]), visit[idx+1]))
    runtime = [(name, a, z) for name, a, z in api if name.startswith("cudaGraphLaunch")]
    assert len(runtime) == len(launches) == 304
    previous = 0
    first = set()
    records = []
    for (i, name, w, us), (_, start, end) in zip(launches, runtime, strict=True):
        # Match the actual host-side submission to the CUDA API record.
        assert (end-start)/1000 < us+4
        if name in ("draft", "target") and (name, w if name == "target" else 0) not in first:
            first.add((name, w if name == "target" else 0))
            events = [(n, a, z) for n,a,z in api if previous <= a < start]
            begin = [a for n,a,z in events if n.startswith("cudaStreamBeginCapture")][-1]
            stop, = [z for n,a,z in events if n.startswith("cudaStreamEndCapture") and a >= begin]
            create, = [(a,z) for n,a,z in events if n.startswith("cudaGraphInstantiate") and a >= stop]
            assert begin < stop <= create[0] < create[1] <= start < end
            records.append(dict(graph=name, first_round=i, width=w if name == "target" else "",
                                capture_ns=stop-begin, instantiate_ns=create[1]-create[0],
                                setup_ns=start-begin, launch_ns=end-start))
        previous = end
    assert [r["width"] for r in records] == ["", *WIDTHS]
    return records


def report():
    with (B / "v51-construction.csv").open() as f:
        timings = list(csv.DictReader(f))
    assert [int(r["width"] or 0) for r in timings] == [0, *WIDTHS]
    for key in ("capture_ns", "instantiate_ns", "setup_ns", "launch_ns"):
        print(key, "sum over first graph visits in ms", sum(int(r[key]) for r in timings)/1e6)
    with OUT.open() as f:
        data = list(csv.DictReader(f))
    for label in [*SAVED[1:3], *LIVE]:
        sub = [r for r in data if r["label"] == label]
        assert tuple(int(r["width"]) for r in sub) == WIDTHS
        print(label, "first six widths, sum of first gaps and later medians in ms",
              *(round(sum(float(r[k]) for r in sub), 3) for k in ("first_gap_ms", "later_median_ms")))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        plan = [r for r in csv.DictReader((B / "v50-demand.csv").open())
                if r["start"] == "a" and r["seed"] == "16"]
        schedule, api = inspect("v51-first")
        for i, (row, visit) in enumerate(zip(plan, schedule, strict=True)):
            assert visit[:4] == [0, i, int(row["width"]), 1]
        timings = constructions(schedule, api)
        with (B / "v51-construction.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(timings[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(timings)
        rows = [r for label in [*SAVED[1:3], *LIVE] for r in measured(label, plan)]
        with OUT.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    report()
