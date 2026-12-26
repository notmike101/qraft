"""Count misses per layer and batch on two local route archives.

Replay scores are for measurement only. Do not pass archived routes to the engine.
Only the export command needs the historical files and NumPy.
"""
from collections import Counter
import csv
from pathlib import Path
import sys

ROOT = Path("benchmarks")
WIDTHS = (1, 2, 3, 4, 6, 8)


def export():
    from capacity41 import fixed, session
    from expert13 import capacities, simulate

    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("workload part width expert_bytes misses_per_layer layers".split())
    for name, task in (("fixed", fixed), ("agent", session)):
        parts, sizes, prior, budget, floor = task()
        cap = capacities(prior, sizes, budget, floor)
        table = Counter()

        def observe(index, request, faults):
            width = int(request[0].sum()) // 8
            assert width in WIDTHS and (request.sum(1) == width * 8).all()
            table.update((index, width, int(size), int(n)) for size, n in zip(sizes, faults))

        simulate(parts, cap, prior, 96, observe=observe)
        for key, value in sorted(table.items()):
            out.writerow((name, *key, value))


def read(file):
    with (ROOT / file).open() as f:
        return list(csv.DictReader(f))


def verify():
    table = read("v44-demand.csv")
    stats = [row for row in read("v43-recent.csv") if row["window"] == "0"]
    counts = {(r["workload"], *(int(r[k]) for k in ("part", "width", "expert_bytes", "misses_per_layer"))):
              int(r["layers"]) for r in table}
    assert len(counts) == len(table)
    keys = {(r["workload"], int(r["part"])) for r in stats}
    for (case, part, width, size, misses), layers in counts.items():
        assert (case,part) in keys and width in WIDTHS
        assert 0 <= misses <= 8*width and size > 0 and layers > 0
    for r in stats:
        sub = [(size, n, l) for (case,idx,w,size,n),l in counts.items()
               if case == r["workload"] and idx == int(r["part"])]
        assert sum(l for _,_,l in sub) == 40*int(r["rounds"])
        assert sum(n*l for _,n,l in sub) == int(r["misses"])
        assert sum(l for _,n,l in sub if n) == int(r["nonempty_fills"])
        assert sum(size*n*l for size,n,l in sub) == int(r["request_bytes"])

    print("case width calls resident single_miss several_misses expert_MB")
    for name in ("fixed", "agent", "known"):
        def group(case, idx):
            return "known" if case == "agent" and idx % 2 == 0 else case
        for width in (*WIDTHS, "batched"):
            rows = [(size, n, l) for (case, idx, w, size, n), l in counts.items()
                    if group(case, idx) == name and (w == width or (width == "batched" and w > 1))]
            if not rows:
                continue
            calls = sum(l for _,_,l in rows)
            if width != "batched" and name != "known":
                label = "agent43-cache-both" if name == "agent" else "v4-v43-live-both-a"
                actual = [r for r in read("v43-session-widths.csv") if r["label"] == label and int(r["width"]) == width]
                assert len(actual) == 1 and calls == 40*int(actual[0]["rounds"])
            print(name, width, calls, *(sum(l for _, n, l in rows if min(2,n)==k) for k in range(3)),
                  round(sum(s*n*l for s,n,l in rows)/1e6, 3))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("Use demand44.py [export] with assertions on")
    export() if sys.argv[1:] else verify()
