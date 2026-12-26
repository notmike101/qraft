"""Measure full warm-request CUDA graphs, preserving overlap and profiler overhead."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

B = Path("benchmarks")
TABLE = B / "v55-reply.csv"


def plan():
    with (B/"v54-requests.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["seed"] == "17"]
    assert len(rows) == 133 and [int(r["round"]) for r in rows] == list(range(133))
    return rows


def demand(log):
    """Replay at the profiler's measured capacity. These miss counts are estimates."""
    from expert13 import capacities, simulate
    from placement54 import fixed
    seq, sizes, p, q, _ = fixed()
    prior = (p + .001*q)/1.001
    used = int(re.search(r"bank_init slots=\d+ bytes=(\d+)", log)[1])
    left = int(re.search(r"ranked_banks min=\d+ max=\d+ remaining=(\d+)", log)[1])
    slots = capacities(prior, sizes, used + left)
    assert slots.sum() == int(re.search(r"expert_cache .*capacity=(\d+)", log)[1]) == 8896
    data = []

    def record(i, w, misses):
        if i == 1:
            data.append((int(w.sum()//320), int((w>0).sum()), int(misses.sum()), int(misses @ sizes)))

    totals = simulate(seq, slots, prior, 96, observe=record)
    assert f"bank_steps=423 misses={totals[0].sum()} link_bytes={totals[0] @ sizes}" in log
    return data


def union(rows):
    cursor = total = 0
    for start, end, *_ in rows:
        assert end > start
        total += max(0, end-max(cursor, start))
        cursor = max(cursor, end)
    return total


def capture(path, arm, vocab, count):
    from compare16 import process
    base, control = process(arm)
    identity = json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    binary = Path(identity["Path"])
    sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    assert sha == identity["Hash"].lower()
    args = json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
    assert args == [*control["args"][1:], "--profile", "--profile-reply", "1", "--runs", "2"]
    db = sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        cmd, = db.execute("SELECT value FROM META_DATA_CAPTURE WHERE name='PROCESS_0:COMMAND'").fetchone()
        assert binary.name in cmd
        streams = [r[0] for r in db.execute("""SELECT s.value FROM ProcessStreams p
                    JOIN StringIds s ON s.id=p.contentId WHERE length(s.value)>0""")]
        log, = [text for text in streams if f"profile_reply=1 rounds={count}" in text]
        output, = [text for text in streams if text != log]
        assert log.count("cached=150000 evaluated=0") == 2 and f"vocab={vocab} target_vocab=248320" in log
        assert "split_pages=1 slots=96000 bytes=786432000" in log
        assert "diagnostic_fixture=read tokens=150000 checksum=12548704799124801328" in log
        # Spec150 prints a newline between replies. Nsight ends collection
        # before the final newline and the per-reply summary are printed.
        lines = (base/"out.txt").read_text(encoding="utf-8").split("# Registry key")
        assert len(lines) >= 4 and not lines[0]
        assert output == "# Registry key".join(lines[:3]).removesuffix("\n")
        ranges = list(db.execute("""SELECT start,end FROM NVTX_EVENTS
                                  WHERE text='target verify' ORDER BY start"""))
        calls = list(db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME
            JOIN StringIds ON nameId=id WHERE value LIKE 'cudaGraphLaunch%' ORDER BY start"""))
        kernels = list(db.execute("""SELECT k.start,k.end,s.value,k.graphId,k.gridY
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY k.start"""))
    finally:
        db.close()
    return log, sha, ranges, calls, kernels


def target_rounds(ranges, calls, kernels):
    graphs = {g for _, _, name, g, _ in kernels if name == "candidates"}
    assert len(graphs) == 6 and ranges
    target = [k for k in kernels if k[3] in graphs]
    cursor = 0
    for j, (a, b) in enumerate(ranges):
        launch, = [(x, y) for x, y in calls if a <= x < y <= b]
        first = cursor
        while cursor < len(target) and target[cursor][0] < b:
            cursor += 1
        nodes = target[first:cursor]
        start, stop = nodes[0][0], max(r[1] for r in nodes)
        assert a <= start < stop <= b and len({v[3] for v in nodes}) == 1
        end, = [r for r in nodes if r[2] == "candidates"]
        assert end[1] == stop
        symbols = Counter(r[2] for r in nodes)
        assert symbols["fill"] == 8 and symbols["copyPlanes"] == 40
        assert symbols["singleGate"] + symbols["tiledGate"] == 40
        assert symbols["jointDown"] + symbols["panelDown"] == 40
        elapsed = Counter()
        for x, y, name, *_ in nodes:
            elapsed[name] += y-x
        copies = [r for r in nodes if r[2] == "copyPlanes"]
        resident = [r for r in nodes if r[2] in ("tiledGate", "singleGate")]
        both = sorted(copies + resident)
        overlap = union(copies) + union(resident) - union(both)
        yield dict(step=j, width=end[4], nodes=len(nodes), target_ns=b-a,
                   launch_ns=launch[1]-launch[0], first_ns=start-a, span_ns=stop-start, busy_ns=union(nodes),
                   copy_ns=elapsed["copyPlanes"], gate_overlap_ns=overlap, fill_ns=elapsed["fill"],
                   gate_ns=union(resident), down_ns=elapsed["jointDown"]+elapsed["panelDown"],
                   input_ns=(elapsed["jointPanel"]+elapsed["gdnInput"]+elapsed["qkvProjection"]+
                             elapsed["narrowInput"]+elapsed["subwarpInput"]),
                   branch_ns=elapsed["laneHC"]+elapsed["teamDown"])
    assert cursor == len(target)


def extract(tag):
    path = Path("profiles", f"v55-full17-{tag}")
    log, sha, ranges, calls, kernels = capture(path, "v55-code24", 24576, 133)
    visits = demand(log)
    assert len(ranges) == len(visits) == 133
    for row, visit, step in zip(target_rounds(ranges, calls, kernels), visits, plan(), strict=True):
        width, distinct, misses, payload = visit
        observed = row.pop("width")
        assert observed == int(step["width"]) == width
        yield dict(capture=tag, step=row.pop("step"), width=width, distinct=distinct, predicted_misses=misses,
                   predicted_expert_bytes=payload, predicted_pages=step["split_pages"], **row, sha256=sha)


def export():
    rows = [*extract("a"), *extract("b")]
    with TABLE.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def report():
    with TABLE.open() as f:
        data = [{k: v if k in ("capture", "sha256") else int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert len(data) == 266 and len({r["sha256"] for r in data}) == 1
    with (B/"v50-demand.csv").open() as f:
        demand_rows = [r for r in csv.DictReader(f) if r["seed"] == "17" and r["start"] == "a"]
    assert len(demand_rows) == 133
    for tag in "ab":
        rows = [r for r in data if r["capture"] == tag]
        for i, (r, step) in enumerate(zip(rows, plan(), strict=True)):
            assert (r["step"], r["width"], r["predicted_pages"]) == (i, int(step["width"]), int(step["split_pages"]))
            assert all(r[k] == data[i][k] for k in ("nodes", "predicted_misses", "predicted_expert_bytes"))
            assert 0 <= r["gate_overlap_ns"] <= r["copy_ns"]
            assert 0 < r["busy_ns"] <= r["span_ns"] <= r["target_ns"] - r["first_ns"]
            assert 0 < r["launch_ns"] <= r["target_ns"]
            assert (r["predicted_expert_bytes"] == 0) == (r["predicted_misses"] == 0)
            assert (r["width"], r["distinct"]) == (int(demand_rows[i]["width"]), int(demand_rows[i]["distinct"]))
        print("Capture", tag, "totals in ms")
        names = [k for k in rows[0] if k.endswith("_ns")]
        print("rounds, distinct layer-experts, predicted misses, predicted pages,", " ".join(n[:-3] for n in names))
        for title, part in (("all", rows), ("first100", rows[:100]), ("last33", rows[100:]),
                            ("small", [r for r in rows if r["width"] < 4]),
                            ("wide", [r for r in rows if r["width"] >= 4]),
                            ("warm8", [r for r in rows if r["width"] == 8 and not r["predicted_misses"]]),
                            ("start8", [r for r in rows[:100] if r["width"] == 8]),
                            ("tail8", [r for r in rows[100:] if r["width"] == 8])):
            print(title, len(part), sum(r["distinct"] for r in part), sum(r["predicted_misses"] for r in part), sum(r["predicted_pages"] for r in part),
                  *[round(sum(r[k] for r in part)/1e6, 3) for k in names])
        for start in (42, 108, 74, 93, 128):
            part = rows[start:start+4]
            print(start, "".join(str(r["width"]) for r in part), sum(r["distinct"] for r in part), sum(r["predicted_misses"] for r in part),
                  *[round(sum(r[k] for r in part)/1e6, 3) for k in ("span_ns","gate_ns","down_ns","copy_ns")])


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions with no arguments or export")
    if sys.argv[1:]:
        export()
    report()
