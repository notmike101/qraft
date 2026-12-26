"""Check the first-reply CUDA traces and time graph setup against expert page placement."""
import csv
from pathlib import Path
import sqlite3
import sys

from check52 import B, LIVE, SAVED
from first51 import inspect, measured, WIDTHS

TRACE = B / "v52-trace.csv"
FIRST = B / "v52-first.csv"


def span_in(interval, part):
    start, end = interval
    return max(0, min(end, part[1]) - max(start, part[0]))


def extract(label, plan):
    from compare16 import process
    tag = label + ("-lite" if label == "v52-prime-early" else "-first")
    schedule, api = inspect(tag, label)
    for i, (row, visit) in enumerate(zip(plan, schedule, strict=True)):
        assert visit[:4] == [0, i, int(row["width"]), 1]
    db = sqlite3.connect(Path("profiles", tag + ".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        moves = list(db.execute("""SELECT k.start,k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName WHERE s.value='movePages' ORDER BY k.start"""))
        setup = list(db.execute("""SELECT start,end FROM NVTX_EVENTS
            WHERE text='verification graph setup'"""))
        first, = db.execute("""SELECT min(start) FROM NVTX_EVENTS WHERE text='draft'""").fetchone()
        top = list(db.execute("""SELECT start,end FROM NVTX_EVENTS
            WHERE text IN ('draft','target verify') ORDER BY start"""))
    finally:
        db.close()
    prime = "prime" in label
    assert len(setup) == int(prime) and moves and moves[-1][1] <= first
    assert len(top) == 188 and top[0][0] == first

    def calls(name):
        return [(a, z) for n,a,z in api if n.startswith(name)]
    starts, ends = calls("cudaStreamBeginCapture"), calls("cudaStreamEndCapture")
    inst, launches = calls("cudaGraphInstantiate"), calls("cudaGraphLaunch")
    assert len(starts) == len(ends) == len(inst) == 22 and len(launches) == 304
    graphs = []
    for (a,_), (_,b), (c,z) in zip(starts, ends, inst, strict=True):
        assert a < b <= c < z
        # Classify only the draft and target, excluding publish and rollback.
        early = z < first
        if early or any(x <= a < z <= y for x,y in top):
            assert early == prime
            graphs.append((a, z))
    assert len(graphs) == 7
    uploads = calls("cudaGraphUpload")
    assert len(uploads) == 7*int(prime)
    if prime:
        assert setup[0][0] <= graphs[0][0] and graphs[-1][1] <= setup[0][1] <= first
        assert all(z <= first for _, z in uploads)
    work = sum(b-a for a,b in graphs)
    overlap = sum(span_in(move, graph) for graph in graphs for move in moves)
    assert 0 <= overlap <= work
    # Retain the longest calls in setup. CUDA capture intervals are host
    # wall time and can include waits on earlier GPU work.
    def longest(prefix):
        durations = sorted([z-a for a,z in calls(prefix)
                            if setup and setup[0][0] <= a <= z <= setup[0][1]], reverse=True)
        return durations + [0, 0]
    kernels = longest("cudaLaunchKernel")
    return dict(label=label, device_event_trace="false" if tag.endswith("-lite") else "auto",
                moves=len(moves), last_move_ns=moves[-1][1]-moves[-1][0],
                setup_ns=sum(b-a for a,b in setup), graph_build_ns=work,
                build_during_moves_ns=overlap,
                setup_during_moves_ns=sum(span_in(m,s) for s in setup for m in moves),
                longest_lookup_ns=longest("cuKernelGetFunction")[0],
                longest_kernel_api_ns=kernels[0], next_kernel_api_ns=kernels[1],
                longest_upload_ns=longest("cudaGraphUpload")[0],
                uploads=len(uploads), graph_launches=len(launches),
                gap_to_first_draft_ns=first-moves[-1][1], sha256=process(label)[1]["sha256"])


def report():
    with TRACE.open() as f:
        base, late, prime = list(csv.DictReader(f))
    assert base["sha256"] == late["sha256"] == prime["sha256"]
    assert base["moves"] == late["moves"] == prime["moves"]
    for row in (base, late, prime):
        print(row["label"], *(k.removesuffix("_ns")+"="+str(round(int(v)/1e6, 3))
                              for k,v in row.items() if k.endswith("_ns")), "ms")
    with FIRST.open() as f:
        data = list(csv.DictReader(f))
    for name in dict.fromkeys(r["label"] for r in data):
        group = [r for r in data if r["label"] == name]
        assert tuple(int(r["width"]) for r in group) == WIDTHS
        print(name, "sum, first gaps and later medians in ms",
              *(round(sum(float(r[k]) for r in group), 3) for k in ("first_gap_ms", "later_median_ms")))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] in (["saved"], ["export"]):
        plan = [r for r in csv.DictReader((B / "v50-demand.csv").open())
                if r["start"] == "a" and r["seed"] == "16"]
        labels = SAVED if sys.argv[1] == "saved" else SAVED + LIVE
        for out, records in [(TRACE, [extract(label, plan) for label in SAVED[:3]]),
                             (FIRST, [r for k in labels for r in measured(k, plan, SAVED[0])])]:
            with out.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
    report()
