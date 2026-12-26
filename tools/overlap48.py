"""Separate expert fill time from concurrent resident work in the v48 profiles."""
import csv
import sqlite3
import sys
from pathlib import Path

from panel_trace import active
from trace48 import WIDTHS, capture

FILE = Path("benchmarks/v48-layers.csv")
STAGES = ("lookup", "copy", "cold", "gate", "down")
HEADER = ["mode", "round", "width", "layer"] + [
    stage + suffix for stage in STAGES for suffix in ("_start_ns", "_end_ns")]


def export(mode):
    capture(mode)  # Check recorded command, hashes, target and draft shapes.
    path = Path("profiles") / ("v48-" + mode + ".sqlite")
    conn = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    try:
        events = list(conn.execute("""SELECT s.value,k.start,k.end,k.gridY,k.gridZ,k.streamId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
    finally:
        conn.close()
    groups = []
    for sym, begin, end, y, z, stream in events:
        if sym == "lookupBank":
            groups.append({})
        if sym == "candidates":
            assert len(groups) % 40 == 0 and WIDTHS[mode][len(groups)//40-1] == y
        if sym not in ("lookupBank", "singleGate", "jointDown", "tiledGate", "panelDown",
                       "copyPlanes", "coldGate"):
            continue
        group = groups[-1]
        assert sym not in group
        group[sym] = (begin, end, z, stream)
    assert len(groups) == 160
    for i, g in enumerate(groups):
        step, layer = divmod(i, 40)
        width = WIDTHS[mode][step]
        copy = g["copyPlanes"]
        if width == 1:
            names = ["lookupBank", "copyPlanes", None, "singleGate", "jointDown"]
            assert copy[2] == 3 and g["singleGate"][3] == copy[3]
        else:
            names = ["lookupBank", "copyPlanes", "coldGate", "tiledGate", "panelDown"]
            assert copy[2] == 2 and g["tiledGate"][3] != copy[3] == g["coldGate"][3]
        assert set(g) == set(names) - {None}
        base = g["lookupBank"][0]
        times = [v - base for key in names for v in (g[key][:2] if key else (base, base))]
        yield [mode, step, width, layer, *times]


def report():
    with FILE.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == HEADER
        data = list(reader)
    assert len(data) == 320
    print("mode round width layers lookup_to_down_ms gate_ms fill_ms overlap_ms exposed_ms down_ms")
    for mode, widths in WIDTHS.items():
        for step, width in enumerate(widths):
            rows = [r for r in data if r["mode"] == mode and int(r["round"]) == step]
            assert [int(r["layer"]) for r in rows] == list(range(40))
            stages = []
            for r in rows:
                assert int(r["width"]) == width
                def interval(name):
                    return int(r[name + "_start_ns"]), int(r[name + "_end_ns"])
                lookup, copy, cold, gate, down = map(interval, STAGES)
                assert lookup[0] == 0 and (cold == (0, 0)) == (width == 1)
                fill = [copy] if width == 1 else [copy, cold]
                assert all(0 <= a < b <= down[0] for a, b in [lookup, *fill])
                # Nsight timestamps of consecutive scalar kernels can overlap
                # slightly (up to 192 ns here). Keep the recorded gate span.
                assert 0 <= gate[0] < min(gate[1], down[0])
                assert gate[1] <= down[0] + (256 if width == 1 else 0)
                assert down[0] < down[1]
                used = active(fill)
                covered = used + active([gate]) - active([*fill, gate])
                assert 0 <= covered <= used
                stages.append((down[0], active([gate]), used, covered, used-covered, active([down])))
            print(mode, step, width, len(rows), *(round(sum(c)/1e6, 4) for c in zip(*stages)))
            # Use a time threshold only to split long and short paths. It
            # cannot reveal the number of experts requested in a layer.
            long = [s for s in stages if s[2] >= 100000]
            print("  >=100 us", len(long), "layers, exposed ms", round(sum(s[4] for s in long)/1e6, 4))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        table = [r for mode in WIDTHS for r in export(mode)]
        with FILE.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(HEADER)
            w.writerows(table)
    elif sys.argv[1:]:
        raise SystemExit("use no arguments or export")
    report()
