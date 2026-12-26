"""Validate exact integer conversion and paired timing for wide expert gates."""
import csv
from pathlib import Path
from statistics import mean
import json
import struct
import sys

from gates19 import read

TYPES = (12, 13)
WIDTHS = (4, 6, 8)
OFFSETS = (24, 96)
BENCH = Path("benchmarks")


SAVED = ["v39-" + suffix for suffix in ("ref", "shift", "shift2", "ref2")]
CONTROL = ["v4-v38-live-three-" + s for s in "ab"]
LIVE = ["v4-v39-live-shift-" + s for s in "ab"]


def validate(labels):
    from compare16 import process, signatures
    from compare19 import check

    check(labels, switch="--shift-gate", marker="shift")
    binary = process("v39-shift")[1]["sha256"]
    for label in labels:
        root, meta = process(label)
        enabled = "shift" in label
        assert signatures(root, "shift_gate=") == (["shift_gate=1"] if enabled else [])
        if label not in CONTROL:
            assert meta["sha256"] == binary
        args = meta["args"][1:]
        if enabled:
            args.remove("--shift-gate")
        if label in SAVED:
            assert args == process("v38-three")[1]["args"][1:]
        else:
            assert args == json.loads((BENCH / "v38-args.json").read_bytes())
        values = [dict(k.split("=") for k in line.split()[1:])
                  for line in signatures(root, "width_cost ")]
        for selected in (False, True):
            subset = [r for r in values if (int(r["width"]) >= 4) == selected]
            assert sum(int(r["rounds"]) for r in subset) == (312 if selected else 233)
            print(label, "wide" if selected else "narrow", "verification ms",
                  round(sum(float(r["verify_ms"]) for r in subset), 4))


def session_widths(labels=None):
    """Compare generation widths on fixed and growing contexts, excluding known inputs."""
    from compare16 import process, signatures

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("label", "width", "rounds", "accepted", "verify_ms", "total_ms"))
    if labels is None:
        labels = [*LIVE, "agent33-reduce", "agent39-cache-shift"]
    for label in labels:
        folder, _ = process(label)
        samples = [dict(item.split("=") for item in line.split()[1:])
                   for line in signatures(folder, "width_cost ")]
        runs = [dict(item.split("=") for item in line.split()) for line in signatures(folder, "run=")]
        assert len(runs) == (4 if label.startswith("agent") else 6)
        for i, run in enumerate(runs):
            rows = [r for r in samples if int(r["run"]) == i]
            assert len(set(r["width"] for r in rows)) == len(rows)
            for key in ("rounds", "accepted"):
                assert sum(int(r[key]) for r in rows) == int(run[key])
            assert sum((int(r["width"]) - 1) * int(r["rounds"]) for r in rows) == int(run["proposals"])
        assert {int(r["run"]) for r in samples} == set(range(len(runs)))
        widths = (1, 2, 3, 4, 6, 8)
        assert {int(r["width"]) for r in samples} == set(widths)
        for width in widths:
            part = [r for r in samples if int(r["width"]) == width]
            writer.writerow([label, width, sum(int(r["rounds"]) for r in part),
                             sum(int(r["accepted"]) for r in part),
                             f'{sum(float(r["verify_ms"]) for r in part):.6f}',
                             f'{sum(float(r["total_ms"]) for r in part):.6f}'])


def agent():
    """Compare the same four live turns with the last published cache review."""
    from compare19 import check

    control, run = "agent33-reduce", "agent39-cache-shift"
    check([control, run], agent=True, switch="--shift-gate", marker="shift",
          additional=("--tile-norm", "--group-three"))
    compare_turns(control, run, LIVE[0], "shift_gate")


def compare_turns(control, run, fixed, flag, *, log_mode=None, same_kv=True):
    from compare16 import process, signatures

    ref, _ = process(control)
    root, meta = process(run)
    assert meta["sha256"] == process(fixed)[1]["sha256"]
    # Multi-mode schedules can use one numeric engine log and distinct CLI flags.
    key, value = log_mode if log_mode is not None else (flag, "1")
    assert signatures(root, key + "=") == [key + "=" + value]
    report = json.loads((root / "agent.json").read_bytes())
    assert all(report[k] for k in (flag, "shift_gate", "tile_norm", "group_three"))
    assert report["input_tokens"] == 192574 and report["source_files"] == 74
    with (ref / "turns.csv").open() as f, (root / "turns.csv").open() as g:
        prior, current = list(csv.DictReader(f)), list(csv.DictReader(g))
    for a, b in zip(prior, current, strict=True):
        for k in ("turn", "task", "passed", "input", "added", "cached", "occupied", "visible",
                  "eos", "rounds", "accepted", "proposed", "misses", "kv_bytes", "expert_bytes"):
            if k == "kv_bytes" and not same_kv:
                assert int(a[k]) % 8192 == 0 and int(b[k]) % 8192 == 0
                continue
            assert a[k] == b[k], (k, a[k], b[k])
    intervals = sum(int(r["visible"]) - 1 for r in current)
    seconds = sum(float(r["last_ms"]) - float(r["ttft_ms"]) for r in current) / 1000
    assert intervals == 4511 and abs(intervals / seconds - report["pooled_visible_tps"]) < 1e-5
    print("Matched 74 source files, all generated IDs and bytes, stops, turn checks and",
          "cache requests" if same_kv else "expert requests")
    print("prefill, follow-up TTFT s, generation, process s", report["prefill_s"],
          report["followup_ttft_median_ms"] / 1000, intervals / seconds, meta["wall"])


def trace():
    from compare16 import process
    from trace_groups import summarize
    import sqlite3

    tag = "v39-wide32"
    summarize(tag)
    base = Path("profiles") / tag
    _, original = process("v38-three")
    args = original["args"][1:]
    args[args.index("--vocab")+1] = "32768"
    args[args.index("--width-ms")+1] = "1000,0,1000,0,1000,1"
    assert json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig")) == args
    meta = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert meta["Hash"].lower() == original["sha256"]
    db = sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    kernels = list(db.execute("""SELECT s.value, k.gridY, k.end-k.start
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        WHERE s.value IN ('tiledGate','rowDown')"""))
    for symbol, y in (("tiledGate", 68), ("rowDown", 72)):
        times = [ns for name, gy, ns in kernels if name == symbol and gy == y]
        assert len(times) == 160 and len(kernels) == 320
        print(symbol, "width 8 ms", sum(times) / 1e6)
    db.close()


def f32(i):
    return struct.unpack("<f", struct.pack("<I", i))[0]


def arithmetic():
    """Exhaust quant and scale fields while setting all surrounding bits to one."""
    cases = 0
    for bits, groups in ((4, (2, 3, 4)), (5, (2, 3, 4))):
        mask = (1 << bits) - 1
        for j in range(8):
            for quant in range(mask + 1):
                packed = ((1 << (bits * 8)) - 1) ^ ((mask ^ quant) << (j * bits))
                words, high = packed & 0xffffffff, packed >> 32
                for group in groups:
                    word = words >> (j // group * group * bits)
                    h = j % group * bits
                    if bits == 5 and j >= 6:
                        word, h = (words >> 30) | (high << 2), (j - 6) * 5
                    elif h > 12:
                        word, h = words >> (j * bits), 0
                    raw = word & (mask << h)
                    for scale in range(64):
                        base = (150 - h) << 23
                        assert scale * raw < (1 << 23)
                        assert f32(base + scale * raw) - f32(base) == quant * scale
                        cases += 1
    assert cases == (16 + 32) * 8 * 3 * 64
    print(cases, "scale, code, position and group combinations matched")
    # Selectors use only byte indices 0..7, so PRMT does no sign replication.
    def perm(lo, hi, selector):
        source = lo | (hi << 32)
        return sum(((source >> (8 * ((selector >> (4 * k)) & 7))) & 255) << (k * 8)
                   for k in range(4))
    for j in range(4):
        for bias in range(64):
            minima = 0x3f3f3f3f ^ ((63 ^ bias) << (8 * j))
            wanted = 0x4b000000 + bias
            assert perm(minima, 0x4b000000, 0x7440 + j) == wanted
            assert perm(0x4b000000, minima, 0x3004 + j) == wanted
            for tid in range(128):
                assert perm(minima, 0x4b000000 | tid, 0x7550 + j) == wanted
    print("All three bias selectors match across four bytes and 128 thread indices")


def weights():
    with (BENCH / "v38-widths.csv").open() as f:
        rows = list(csv.DictReader(f))
    counts = {}
    for row in rows:
        w = int(row["width"])
        assert counts.setdefault(w, int(row["rounds"])) == int(row["rounds"])
    assert sum(counts.values()) == 545
    return {i: counts[i] for i in WIDTHS}


def collected(prefix):
    for side in "ab":
        table, layers = read(Path("results") / f"v39-{prefix}{side}.log", len(OFFSETS) * len(WIDTHS))
        assert layers == {12: 24, 13: 16}
        for (offset, width, kind, arm), us in sorted(table.items()):
            yield side, offset, width, kind, arm, us


def summary(rows):
    data = {}
    for side, off, w, q, arm, us in rows:
        key = side, int(off), int(w), int(q), int(arm)
        assert key not in data and 0 < float(us) < 1000
        data[key] = float(us)
    assert len(data) == 2 * len(OFFSETS) * len(WIDTHS) * len(TYPES) * 14
    counts = weights()
    print("weights", counts)
    for q in TYPES:
        print("type", q, "arm weighted_mean_pct worst_pct a24 a96 b24 b96")
        for arm in range(14):
            delta = []
            for side in "ab":
                for off in OFFSETS:
                    def cost(a):
                        return sum(data[side, off, w, q, a] * counts[w] for w in WIDTHS)
                    delta.append(100 * (cost(arm) / cost(0) - 1))
            print(arm, *(f"{x:.3f}" for x in (mean(delta), max(delta), *delta)))
        for w in WIDTHS:
            changes = {}
            for arm in range(14):
                changes[arm] = [100 * (data[s, off, w, q, arm] / data[s, off, w, q, 0] - 1)
                                for s in "ab" for off in OFFSETS]
            best = min(changes, key=lambda a: mean(changes[a]))
            print("width", w, "best arm", best, "changes %", *[round(v, 3) for v in changes[best]])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["session-widths"]:
        session_widths()
        sys.exit(0)
    if sys.argv[1:] == ["agent"]:
        agent()
        sys.exit(0)
    if sys.argv[1:] == ["trace"]:
        trace()
        sys.exit(0)
    if sys.argv[1:] in (["saved"], ["fixed"], ["blocks"], ["widths"]):
        from check38 import blocks, width_table
        if sys.argv[1] == "blocks":
            blocks("v39")
        elif sys.argv[1] == "widths":
            width_table(SAVED + CONTROL + LIVE)
        else:
            validate(SAVED if sys.argv[1] == "saved" else CONTROL + LIVE)
        sys.exit(0)
    if sys.argv[1:] not in ([], ["export"], ["local"]):
        raise ValueError("expected local, export or no arguments")
    arithmetic()
    for prefix in ("", "perm-"):
        path = BENCH / f"v39-{prefix}gates.csv"
        print(path.as_posix())
        if sys.argv[1:]:
            samples = list(collected(prefix))
            summary(samples)
            if sys.argv[1:] == ["export"]:
                with path.open("w", newline="") as out:
                    writer = csv.writer(out, lineterminator="\n")
                    writer.writerow(("process", "offset", "width", "type", "arm", "median_us_per_layer"))
                    writer.writerows(samples)
        else:
            with path.open() as f:
                reader = csv.reader(f)
                next(reader)
                summary(reader)
