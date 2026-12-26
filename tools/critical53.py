"""Audit actual gate dispatch and host fills in four adaptive verification graphs."""
from collections import Counter
import csv
from pathlib import Path
import re
import sqlite3
import sys

from check53 import B
from trace49 import capture

OUT = B / "v53-critical.csv"
WIDTHS = (3, 8, 4, 1)
TRIALS = ("v53-plain", "v53-both", "v53-both-repeat", "v53-plain-repeat")


def extract(label):
    tag = label + "-nsys"
    arm = label.removesuffix("-repeat")
    sha = capture(tag, arm)[0][-1]
    changed = arm == "v53-both"
    db = sqlite3.connect(Path("profiles", tag+".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        kernels = list(db.execute("""SELECT s.value,k.start,k.end,k.gridX,k.gridY,k.graphId,t.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            JOIN StringIds t ON t.id=k.demangledName ORDER BY k.start"""))
    finally:
        db.close()
    schedule = [(k[4], k[5]) for k in kernels if k[0] == "candidates"]
    assert tuple(w for w,g in schedule) == WIDTHS
    for w, graph in schedule:
        steps = [k for k in kernels if k[5] == graph]
        lookups = [i for i,k in enumerate(steps) if k[0] == "lookupBank"]
        downs = [i for i,k in enumerate(steps) if k[0] == ("jointDown" if w == 1 else "panelDown")]
        assert len(lookups) == len(downs) == 40
        layers = Counter()
        costs = Counter()
        for layer, (i, j) in enumerate(zip(lookups, downs, strict=True)):
            # Start timestamps can precede the end of the previous kernel by
            # tens of ns. Sum the fork-to-join interval only once per layer.
            assert i < j
            mid = steps[i+1:j]
            by_name = {k[0]: k for k in mid}
            assert len(by_name) == len(mid)
            names = {"copyPlanes", "singleGate"} if w == 1 else {"copyPlanes", "coldGate", "tiledGate"}
            vector = changed and w >= 4
            if vector:
                names.add("packInputs")
                pack = by_name["packInputs"]
                assert pack[3:5] == (4,w)
                costs["pack"] += pack[2]-pack[1]
            assert set(by_name) == names
            gate = by_name["singleGate" if w == 1 else "tiledGate"]
            q, threads, blocks, unroll, mode, *flags = map(int, re.findall(r"\((?:int|bool)\)(\d+)",gate[6]))
            layers[q] += 1
            assert threads == 128 and blocks == 8 and q in (12,13)
            base = 4 if q == 12 else 2
            if w == 1:
                assert mode == ((20 if q == 12 else 18) if changed else 5)
                assert unroll == (4 if q == 12 else 8)
            elif w == 3:
                assert mode == (17 if changed else 5)
                assert unroll == (8 if changed and q == 13 else base)
                assert gate[4] == (25 if changed and q == 12 else 27)
            else:
                assert mode == 17 and unroll == (8 if vector else base)
                assert flags[-3:] == ([1,0,1] if vector else [0,0,0])
                assert gate[4] == 8*w+w//2
            costs["gate"] += gate[2]-gate[1]
            costs["slot"] += steps[j][1]-steps[i][1]
            fill = by_name["copyPlanes"]
            last = by_name.get("coldGate",fill)
            costs["side"] += last[2]-fill[1]
            # Exclude idle time between the copy and cold gate. Clip
            # sub-microsecond timestamp overlap on the same stream.
            active = [(fill[1], fill[2])]
            if w > 1:
                active.append((max(fill[2], last[1]), last[2]))
            for begin, end in active:
                assert end >= begin
                costs["active"] += end - begin
                costs["overlap"] += max(0, min(end, gate[2]) - max(begin, gate[1]))
            delay = max(0, gate[1] - (pack[2] if vector else steps[i][2]))
            costs["dispatch"] += delay
            if delay > costs["max_dispatch"]:
                costs["max_dispatch"] = delay
                costs["worst"] = layer
        assert layers == {12:24, 13:16}
        # Kernel duration sums give scale for other candidates. They are
        # not exclusive portions of end-to-end latency.
        def duration(name, count):
            selected = [k for k in steps if k[0] == name]
            assert len(selected) == count, (name, w, len(selected))
            return sum(k[2]-k[1] for k in selected)

        yield dict(label=label, width=w, layers=sum(layers.values()), gate_ns=costs["gate"],
                   pack_ns=costs["pack"], lookup_to_down_ns=costs["slot"],
                   fill_path_ns=costs["side"], fill_active_ns=costs["active"],
                   gate_overlap_ns=costs["overlap"], dispatch_ns=costs["dispatch"],
                   max_dispatch_ns=costs["max_dispatch"], max_dispatch_layer=costs["worst"],
                   down_ns=duration("jointDown" if w == 1 else "panelDown", 40),
                   joint_panel_ns=duration("jointPanel", 0 if w == 1 else 40),
                   attend_tile_ns=duration("attendTile", 10), sha256=sha)


def report():
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * len(TRIALS) and len({r["sha256"] for r in rows}) == 1
    for i, name in enumerate(TRIALS):
        part = rows[4*i:4*i+4]
        assert [int(r["width"]) for r in part] == list(WIDTHS)
        for r in part:
            assert r["label"] == name and int(r["layers"]) == 40
            has_pack = name.startswith("v53-both") and int(r["width"]) >= 4
            assert (int(r["pack_ns"]) > 0) == has_pack
            assert 0 <= int(r["gate_overlap_ns"]) <= min(int(r["fill_active_ns"]), int(r["gate_ns"]))
            assert int(r["fill_active_ns"]) <= int(r["fill_path_ns"])
            assert int(r["max_dispatch_ns"]) <= int(r["dispatch_ns"])
        sums = [k for k in part[0] if k.endswith("_ns") and not k.startswith("max_")]
        print(name, "ms", *(k[:-3] for k in sums))
        for r in part:
            print(r["width"], *(round(int(r[k])/1e6, 4) for k in sums))
        print("sum", *(round(sum(int(r[k]) for r in part)/1e6, 4) for k in sums))
        worst = max(part, key=lambda r: int(r["max_dispatch_ns"]))
        print("max dispatch gap us, width and layer", int(worst["max_dispatch_ns"])/1000,
              worst["width"], worst["max_dispatch_layer"])


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("enable assertions and use no arguments or export")
    if sys.argv[1:]:
        data = [row for arm in TRIALS for row in extract(arm)]
        with OUT.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    report()
