"""Audit grouped expert products on local 150K and growing-session traces."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

from compare16 import process, signatures
from compare18 import compare
from demand21 import read
from expert13 import load


ROOT = Path("results")
SAVED = ["v38-" + name for name in ("ref", "three", "three2", "ref2")]
LIVE = ["v4-v38-live-three-" + letter for letter in "ab"]
CONTROL = ["v4-v37-live-norm-" + letter for letter in "ab"]


def account(label, seq, cost):
    # Sum packed gate, up and down bytes once per logical group. No hardware counters here.
    data = np.concatenate(seq)
    widths = data[:, 0, :].sum(1)//8
    total = saved = beyond_four = 0
    print("trace width rounds triples original_weight_bytes avoided_weight_bytes second_group_bytes")
    for width in (1, 2, 3, 4, 6, 8):
        a = data[widths == width]
        baseline = ((a+1)//2 if width < 4 else (a+3)//4).sum(axis=2) @ cost
        triples = (a%4 == 3).sum(axis=2)
        extra = int((triples @ cost).sum()) if width == 3 else 0
        # With at most eight positions, an expert used five or more times
        # costs a second set of matrix reads even after grouping triples.
        repeated = int(((a > 4).sum(axis=2) @ cost).sum())
        assert int(((a > 0).sum(axis=2) @ cost).sum()) + extra + repeated == int(baseline.sum())
        total += int(baseline.sum())
        saved += extra
        beyond_four += repeated
        print(label, width, len(a), int(triples.sum()), int(baseline.sum()), extra, repeated)
    print("overall", total, saved, round(100 * saved / total, 4), "%")
    print("after grouping triples", total - saved, "second group", beyond_four,
          round(100 * beyond_four / (total - saved), 4), "%")


def routes():
    path = Path("results/v38-audit-routes.bin")
    labels = ["v37-tile", "v38-audit"]
    compare(labels, False, ("--audit-experts", str(path)))
    first, second = [process(x) for x in labels]
    assert first[1]["sha256"] == second[1]["sha256"]
    for key in ("widths_123468 ", "bank_steps=", "kv_misses="):
        assert signatures(first[0], key) == signatures(second[0], key)
    seq, _, cost, counts = load(path)
    links = [int(line.split("link_bytes=")[1]) for line in signatures(second[0], "bank_steps=")]
    assert (counts @ cost == links).all()
    account("fixed", seq, cost)
    parts, _, cost, *_ = read("agent34-aging")
    account("agent", parts[1::2], cost)
    account("known", parts[::2], cost)


def sample_rows():
    for name in ("a", "b"):
        path = ROOT / f"v38-{name}.log"
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("triple "):
                yield dict(process=name, **dict(word.split("=") for word in line.split()[1:]))


def sweep(rows):
    assert {r["process"] for r in rows} == {"a", "b"}
    print("process offset width triples arm median_ms median_paired_change_pct faster_passes")
    for name in ("a", "b"):
        by = {}
        groups = {}
        for row in rows:
            if row["process"] != name:
                continue
            offset, w, arm, p, count, exact = (int(row[k]) for k in
                                               ("offset", "width", "arm", "pass", "count", "exact"))
            assert offset in (24, 96) and w in (3, 4, 6, 8)
            assert 0 <= arm < (6 if w == 3 else 2) and 0 <= p < 12
            assert count == groups.setdefault((offset, w), count) and count > 0
            assert exact == w * 18432 * 40 and 0 < float(row["ms"]) < 1000
            values = by.setdefault((offset, w, arm), {})
            assert p not in values
            values[p] = float(row["ms"])
        for offset in (24, 96):
            for w in (3, 4, 6, 8):
                arms = range(6 if w == 3 else 2)
                times = [by[offset, w, a] for a in arms]
                assert all(len(t) == 12 for t in times)
                for a, t in enumerate(times):
                    change = [100 * (t[i] / times[0][i] - 1) for i in range(12)]
                    print(name, offset, w, groups[offset, w], a, f"{median(t.values()):.6f}",
                          f"{median(change):.3f}", sum(v < 0 for v in change))


def width_table(labels):
    """Preserve all widths so that unaffected work is a visible timing control."""
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["label", "width", "rounds", "accepted", "verify_ms", "total_ms"])
    reference = None
    for label in labels:
        folder, _ = process(label)
        rows = [dict(item.split("=") for item in text.split()[1:])
                for text in signatures(folder, "width_cost ")]
        stats = {}
        for width in (1, 2, 3, 4, 6, 8):
            sub = [row for row in rows if int(row["width"]) == width]
            assert sorted(int(row["run"]) for row in sub) == list(range(6))
            rounds = sum(int(row["rounds"]) for row in sub)
            accepted = sum(int(row["accepted"]) for row in sub)
            verify = sum(float(row["verify_ms"]) for row in sub)
            total = sum(float(row["total_ms"]) for row in sub)
            assert 0 < verify <= total and 0 <= accepted <= (width - 1) * rounds
            stats[width] = (rounds, accepted)
            writer.writerow([label, width, rounds, accepted, f"{verify:.6f}", f"{total:.6f}"])
        if reference is None:
            reference = stats
        assert stats == reference


def compare_widths(path):
    """Recompute the contribution of changed and unchanged widths without log archives."""
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    widths = (1, 2, 3, 4, 6, 8)
    groups = SAVED + CONTROL + LIVE
    assert len(rows) == len(widths) * len(groups)
    costs = {}
    schedule = {}
    for row in rows:
        label, width = row["label"], int(row["width"])
        assert label in groups and width in widths and (label, width) not in costs
        work = int(row["rounds"]), int(row["accepted"])
        assert schedule.setdefault(width, work) == work
        verify = float(row["verify_ms"])
        assert 0 < verify <= float(row["total_ms"])
        costs[label, width] = verify
    assert sum(n for n, _ in schedule.values()) == 545
    assert sum(a for _, a in schedule.values()) == 1586
    assert sum((w - 1) * n for w, (n, _) in schedule.items()) == 1867
    print("prefix width control_ms grouped_ms change_pct")
    controls = [SAVED[0], SAVED[-1]]
    for kind, before, after in (("saved", controls, SAVED[1:3]), ("fresh", CONTROL, LIVE)):
        for w in widths:
            old = sum(costs[tag, w] for tag in before)
            new = sum(costs[tag, w] for tag in after)
            print(kind, w, f"{old:.3f}", f"{new:.3f}", f"{100 * (new / old - 1):.3f}")


def blocks(version="v38"):
    profile, rollback = [(ROOT / (version + "-" + name + ".log")).read_text(encoding="utf-8-sig")
                         for name in ("profile", "rollback")]
    for width in (1, 2, 3, 4, 6, 8):
        assert f"exact width={width} logits=5959680" in profile
    assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in rollback
    assert "verified forced loads=29966 plane comparisons=89898" in rollback
    print("Six widths, rollback and forced loads passed")


def matched(labels, active, agent=False):
    compare(labels, agent, ("--group-three",))
    previous = None
    hashes = set()
    for label in labels:
        root, meta = process(label)
        args = meta["args"][1:]
        on = label in active
        assert args.count("--group-three") == int(on)
        assert signatures(root, "group_three=") == (["group_three=1"] if on else [])
        assert not any(k in args for k in ("--profile", "--launch-clock", "--audit-experts", "--row-aging"))
        if on:
            args.remove("--group-three")
        if agent:
            args[args.index("--agent-session") + 1] = "session"
        elif "--fresh" in args:
            assert args == json.loads(Path("benchmarks/v37-args.json").read_bytes())
        else:
            assert args == process("v37-tile")[1]["args"][1:]
        if label in active or label in SAVED:
            hashes.add(meta["sha256"])
        rows = [dict(k.split("=") for k in line.split()) for line in signatures(root, "run=")]
        keys = ("seed", "visible", "eos", "accepted", "proposals", "rollbacks", "fallbacks", "rounds")
        width_rows = [dict(k.split("=") for k in line.split()[1:])
                      for line in signatures(root, "width_cost ")]
        narrow = [r for r in width_rows if r["width"] == "3"]
        rounds = sum(int(r["rounds"]) for r in narrow)
        assert rounds > 0
        print(label, "width 3", rounds, "rounds, mean verify ms",
              round(sum(float(r["verify_ms"]) for r in narrow)/rounds, 5))
        work = [tuple(row[key] for key in keys) for row in rows]
        state = signatures(root, ("widths_123468 ", "bank_steps=", "kv_misses=", "agent_done=",
                                  "expert_cache ", "relocate ", "sweep_space="))
        assert len(signatures(root, "widths_123468 ")) == len(rows)
        if previous is None:
            previous = args, work, state
        assert (args, work, state) == previous
    assert hashes == {process("v38-three")[1]["sha256"]}
    print("Matched widths, inputs, acceptance, rollback, expert fills and KV requests")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for arg in sys.argv[1:]:
        if arg == "routes":
            routes()
        elif arg == "sweep":
            sweep(list(sample_rows()))
        elif arg == "published":
            with Path("benchmarks/v38-samples.csv").open(newline="") as source:
                sweep(list(csv.DictReader(source)))
            compare_widths(Path("benchmarks/v38-widths.csv"))
        elif arg == "widths":
            width_table(SAVED + CONTROL + LIVE)
        elif arg == "blocks":
            blocks()
        elif arg == "saved":
            matched(SAVED, SAVED[1:3])
        elif arg == "fixed":
            matched(CONTROL + LIVE, LIVE)
        elif arg == "agent":
            matched(["agent37-norm", "agent38-three"], ["agent38-three"], True)
        else:
            raise ValueError(arg)
