"""Budget verification time by stream, keeping proposal widths and work fixed."""
import csv
from math import isclose
import sys

import check48
from check48 import B

WIDTHS = (1, 2, 3, 4, 6, 8)
POOLED, FLOOR = 305.351, 300.


def export(version, audit):
    from compare16 import process, signatures
    audit.validate(audit.BASE + audit.LIVE)
    records = []
    for start, label in zip("AB", audit.LIVE, strict=True):
        folder, _ = process(label)
        with (folder / "timings.csv").open() as f:
            runs = list(csv.DictReader(f))
        for line in signatures(folder, "width_cost "):
            r = dict(entry.split("=") for entry in line.split()[1:])
            run = int(r.pop("run"))
            assert 0 <= run < len(runs) and run == int(runs[run]["run"])
            records.append(dict(start=start, seed=runs[run]["seed"], **r))
    with (B / f"{version}-seed-widths.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def read(version="v48", live=check48.LIVE):
    with (B / f"{version}-seed-widths.csv").open() as f:
        data = list(csv.DictReader(f))
    with (B / "coding150k.csv").open() as f:
        runs = [r for r in csv.DictReader(f) if r["build"] == version]
    with (B / f"{version}-fixed-widths.csv").open() as f:
        totals = [r for r in csv.DictReader(f) if r["label"] in live]
    assert len(runs) == len(totals) == 12
    keys = [(s, str(i)) for s in "AB" for i in range(16, 22)]
    assert [(r["start"], r["seed"]) for r in runs] == keys
    assert len({(r["start"], r["seed"], r["width"]) for r in data}) == len(data)
    assert {(r["start"], r["seed"]) for r in data} == set(keys)
    assert {(r["label"], int(r["width"])) for r in totals} == {(s, w) for s in live for w in WIDTHS}
    for r in totals:
        part = [t for t in data if t["start"].lower() == r["label"][-1] and t["width"] == r["width"]]
        for k in ("rounds", "accepted", "verify_ms", "total_ms"):
            assert isclose(sum(float(t[k]) for t in part), float(r[k]), rel_tol=0, abs_tol=1e-5)
    result = []
    for key, run in zip(keys, runs, strict=True):
        costs = dict.fromkeys(WIDTHS, 0.)
        part = [r for r in data if (r["start"], r["seed"]) == key]
        for r in part:
            w = int(r["width"])
            assert w in costs and 0 < float(r["verify_ms"]) <= float(r["total_ms"])
            assert int(r["rounds"]) > 0 and 0 <= int(r["accepted"]) <= (w-1)*int(r["rounds"])
            costs[w] = float(r["verify_ms"])
        for k in ("rounds", "accepted"):
            assert sum(int(r[k]) for r in part) == int(run[k])
        assert sum(int(r["rounds"])*(int(r["width"])-1) for r in part) == int(run["proposals"])
        intervals = int(run["visible"])-1
        ms = float(run["stream_ms"])
        assert isclose(1000*intervals/ms, float(run["visible_tps"]), abs_tol=1e-5)
        result.append(("".join(key), intervals, ms, costs))
    return result


def report(version="v48", live=check48.LIVE):
    rows = read(version, live)
    n = sum(x[1] for x in rows)
    elapsed = sum(x[2] for x in rows)
    gap = max(0., elapsed - 1000*n/POOLED)
    deficits = [max(0., ms-1000*count/FLOOR) for _, count, ms, _ in rows]
    print("ms to recover for pooled goal", round(gap, 3))
    print("ms to recover for both goals if savings can target individual replies",
          round(max(gap, sum(deficits)), 3))
    print("start+seed ms_to_floor verify_ms_by_width_1_2_3_4_6_8")
    for (key, _, _, costs), delta in zip(rows, deficits, strict=True):
        print(key, round(delta, 3), *(round(costs[w], 2) for w in WIDTHS))
    print("widths pooled_reduction_pct both_reduction_pct binding_stream")
    for group in (WIDTHS, (1,), (2,), (1, 2, 3, 6), (4, 6, 8), (8,), (2, 3, 4, 6, 8)):
        affected = [sum(costs[w] for w in group) for _, _, _, costs in rows]
        required = [d/c if c else (float("inf") if d else 0.) for d, c in zip(deficits, affected)]
        pooled = gap/sum(affected)
        worst = max(required)
        key = rows[required.index(worst)][0] if worst > pooled else "pooled"
        print(",".join(map(str, group)), round(100*pooled, 3), round(100*max(pooled, worst), 3), key)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v49", action="store_true", help="Use linear scheduling trials")
    versions.add_argument("--v50", action="store_true", help="Use queued replay trials")
    versions.add_argument("--v51", action="store_true", help="Use direct journal trials")
    versions.add_argument("--v52", action="store_true", help="Use graph setup trials")
    versions.add_argument("--v53", action="store_true", help="Use specialized gate trials")
    versions.add_argument("--v57", action="store_true", help="Use packed activation trials")
    versions.add_argument("--v56", action="store_true", help="Use adaptive batch price trials")
    versions.add_argument("--v55", action="store_true", help="Use the 26,624-row proposal trials")
    versions.add_argument("--v54", action="store_true", help="Use split page budgets")
    parser.add_argument("action", nargs="?", choices=["export"])
    args = parser.parse_args()
    if args.v57:
        import check57
        version, audit = "v57", check57
    elif args.v56:
        import check56
        version, audit = "v56", check56
    elif args.v55:
        import check55
        version, audit = "v55", check55
    elif args.v54:
        import check54
        version, audit = "v54", check54
    elif args.v53:
        import check53
        version, audit = "v53", check53
    elif args.v52:
        import check52
        version, audit = "v52", check52
    elif args.v51:
        import check51
        version, audit = "v51", check51
    elif args.v50:
        import check50
        version, audit = "v50", check50
    elif args.v49:
        import check49
        version, audit = "v49", check49
    else:
        version, audit = "v48", check48
    if args.action:
        export(version, audit)
    report(version, audit.LIVE)
