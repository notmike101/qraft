"""Relate measured warm delivery to the FIFO requests in the two v54 layouts."""
import csv
from statistics import median
import sys

import numpy as np

from budget54 import PAGE
from check54 import B, FLAT, SPLIT, expected
from warm52 import gaps_by_start, table

OUT = B / "v54-requests.csv"


def export():
    from budget54 import inputs, replay
    from check54 import BASE, LIVE, validate
    validate(BASE + LIVE)
    order, steps, _, seq, *_ = inputs()
    layouts = []
    for plan in (FLAT, SPLIT):
        layers = [list(replay(rank, streams, pages, rounds=True))
                  for rank, streams, pages in zip(order, steps, plan, strict=True)]
        totals = [np.sum(layer_counts, axis=0) for layer_counts in zip(*layers, strict=True)]
        assert [sum(t) for t in totals] == expected(plan)
        layouts.append(totals)
    with OUT.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(("seed", "round", "width", "uniform_pages", "split_pages"))
        for seed, (stream, flat, split) in enumerate(zip(seq, *layouts, strict=True), 16):
            widths = stream.sum((1, 2)).astype(int) // 320
            for i, (w, a, b) in enumerate(zip(widths, flat, split, strict=True)):
                out.writerow((seed, i, w, a, b))


def rounds():
    rows = [{k: int(v) for k, v in row.items()} for row in table(OUT.name)]
    assert len(rows) == 518
    for name, plan in (("uniform_pages", FLAT), ("split_pages", SPLIT)):
        for seed, count in enumerate(expected(plan), 16):
            part = [r for r in rows if r["seed"] == seed]
            assert sum(r[name] for r in part) == count
            assert [r["round"] for r in part] == list(range(len(part)))
            assert all(0 <= r[name] <= 8 * r["width"] * 512 for r in part)
    schedule = [r for r in table("v50-demand.csv") if r["start"] == "a"]
    assert all(all(r[k] == int(ref[k]) for k in ("seed", "round", "width"))
               for r, ref in zip(rows, schedule, strict=True))
    warm = [r for r in rows if r["seed"] != 16]
    prev = gaps_by_start("v53", "both")
    test = gaps_by_start("v54", "split", expected_pages=expected(SPLIT))
    for (tag, old), (other, new) in zip(prev, test, strict=True):
        assert tag == other and len(old) == len(new) == len(warm) == 424
        data = []
        for a, b, r in zip(old, new, warm, strict=True):
            assert all(a[k] == b[k] for k in a if k != "gap")
            assert all(a[k] == r[k] for k in ("seed", "round", "width"))
            data.append(dict(b, **{k: r[k] for k in ("uniform_pages", "split_pages")},
                             saved=a["gap"] - b["gap"]))
        yield tag, data


def report(tag, rows):
    # Same position, width, expert requests and preceding rollback in each pair.
    # Use all changes, including increases. A positive difference is a saving.
    runs = [r for r in table("coding150k.csv") if r["start"] == tag and int(r["seed"]) != 16]
    print("Start", tag, "more/fewer/same pages, saved MB, saved stream ms, saved burst ms, median saved us")
    for seed in (None, 17, 18, 19, 20, 21):
        part = [r for r in rows if seed is None or r["seed"] == seed]
        pages = np.array([r["uniform_pages"] - r["split_pages"] for r in part])
        saved = [r["saved"] for r in part]
        times = []
        for version in ("v53", "v54"):
            selected = [r for r in runs if r["build"] == version and (seed is None or int(r["seed"]) == seed)]
            assert sum(int(r["rounds"]) for r in selected) == len(part)
            times.append(sum(float(r["stream_ms"]) for r in selected))
        print(seed or "all", *(int(np.sum(s)) for s in (pages < 0, pages > 0, pages == 0)),
              round(sum(pages)*PAGE/1e6, 3), round(times[0] - times[1], 3),
              round(sum(saved), 3), round(1000*median(saved), 2))
    slow = [r for r in rows if r["seed"] == 17]
    mb = sum(r["split_pages"] * PAGE for r in slow) / 1e6
    print("seed 17, faster bursts and remaining MB", sum(r["saved"] > 0 for r in slow), round(mb, 3))
    print("seed 17, first 100 and last 33 burst savings ms",
          *[round(sum(r["saved"] for r in part), 3) for part in (slow[:100], slow[100:])])
    # The linear projection is a scale check. Reaching zero fills could
    # require memory currently used by experts and change all these times.
    y = np.array([r["saved"] for r in rows])
    print("grouping, RMSE before and after (us), slope (us/MB), projected ms on seed 17")
    for labels in (("width",), ("seed", "width")):
        keys = [tuple(r[k] for k in labels) for r in rows]
        groups = sorted(set(keys))
        x = np.array([[*(key == g for g in groups),
                       (r["uniform_pages"] - r["split_pages"]) * PAGE / 1e6]
                      for key, r in zip(keys, rows, strict=True)])
        assert np.linalg.matrix_rank(x) == len(groups) + 1
        errors = []
        for design in (x[:, :-1], x):
            fit = np.linalg.lstsq(design, y, rcond=None)[0]
            errors.append(round(1000 * np.mean((y - design @ fit)**2)**.5, 2))
        print("+".join(labels), *errors, round(1000 * fit[-1], 2), round(mb * fit[-1], 2))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions and no arguments or export")
    if sys.argv[1:]:
        export()
    for label, data in rounds():
        report(label, data)
