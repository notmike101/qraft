"""Compare uniform and split FIFO budgets at equal resident capacity."""
import csv
import sys

from check50 import B, FIELDS, export_saved

SAVED = ["v54-flat", "v54-split", "v54-split2", "v54-flat2"]
LIVE = ["v4-v54-live-split-" + t for t in "ab"]
BASE = ["v4-v53-live-both-" + t for t in "ab"]
AGENT = ["agent53-cache-both", "agent54-cache-split"]
TABLE = B / "v54-saved.csv"
SPLIT = [20000, 10000, 10000, 10000, 10000, 11000, 11000, 14000]
FLAT = [12000]*8


def expected(plan):
    assert sum(plan) == 96000
    with (B/"v54-budget.csv").open() as f:
        rows = list(csv.DictReader(f))
    counts = []
    for i, n in enumerate(plan, 2):
        part = [r for r in rows if int(r["pages"]) == n]
        assert [int(r["seed"]) for r in part] == list(range(16, 22))
        counts.append([int(r[f"kv_misses_{i}"]) for r in part])
    return [sum(t) for t in zip(*counts, strict=True)]


def validate(labels):
    from compare16 import process, signatures
    from compare18 import compare
    from check45 import validate_ranks
    validate_ranks()
    compare(labels, False, ("--split-pages",), draft_rows={k: 24576 for k in labels})
    control = None
    binary = process(SAVED[0])[1]["sha256"]
    for label in labels:
        root, meta = process(label)
        split = "split" in label
        if label in BASE or label == "v53-both":
            assert meta["sha256"] == "e25e98cf3086c5cb761a39558059acec1c14da16aac84430ca28f5a7eb60e07a"
        else:
            assert meta["sha256"] == binary
        assert meta["args"].count("--split-pages") == int(split)
        assert signatures(root, "split_pages=") == (["split_pages=1 slots=96000 bytes=786432000"] if split else [])
        work = signatures(root, ("widths_123468 ", "expert_cache ", "bank_steps="))
        if control is None:
            control = work
        assert work == control, label
        kv = expected(SPLIT if split else FLAT)
        assert signatures(root, "kv_misses=") == [f"kv_misses={n} kv_link_bytes={n*8192}" for n in kv]
    print("Matched schedules and expert requests. KV requests equal independent FIFO replay.")


def validate_agent():
    from compare16 import process, signatures
    from compare18 import compare
    from check39 import compare_turns
    compare(AGENT, True, ("--split-pages",), draft_rows={k: 24576 for k in AGENT})
    ref, old = process(AGENT[0])
    run, meta = process(AGENT[1])
    assert "--split-pages" not in old["args"] and meta["args"].count("--split-pages") == 1
    assert signatures(run, "split_pages=") == ["split_pages=1 slots=96000 bytes=786432000"]
    for key in ("bank_steps=", "widths_123468 ", "expert_cache "):
        assert signatures(ref, key) == signatures(run, key)
    compare_turns(*AGENT, LIVE[0], "split_pages", log_mode=("split_pages", "1 slots=96000 bytes=786432000"),
                  same_kv=False)


def report():
    with TABLE.open() as f:
        rows = list(csv.DictReader(f))
    with (B/"coding150k.csv").open() as f:
        ref = [r for r in csv.DictReader(f) if r["build"] == "v53" and r["start"] == "A"]
    assert len(rows) == 24 and len(ref) == 6 and len({r["executable_sha256"] for r in rows}) == 1
    for idx, r in enumerate(rows):
        j = idx % 6
        assert r["label"] == SAVED[idx//6] and int(r["seed"]) == 16+j
        assert all(r[k] == rows[j][k] for k in FIELDS[:-1]+["bank_steps", "fallbacks"])
        assert all(r[k] == ref[j][k] for k in FIELDS[:6]+["output_ids_sha256"])
        assert not int(r["fallbacks"]) and int(r["free"]) >= 640*2**20
        count = expected(SPLIT if "split" in r["label"] else FLAT)[j]
        assert int(r["kv_misses"]) == count and int(r["kv_link_bytes"]) == count*8192
        assert abs(float(r["gen_tps"])*float(r["visible_ms"])/1000 - (int(r["visible"])-1)) < .001
    print("group pooled_tps min_tps mean_clock_MHz min_free_MiB ms_per_reply")
    for name in [*SAVED, "flat", "split"]:
        g = [r for r in rows if r["label"] == name or r["label"][4:].rstrip("2") == name]
        repetitions = len(g)//6
        assert sum(int(r["rounds"]) for r in g) == repetitions * 518
        ms = [sum(float(r["visible_ms"]) for r in g[i::6])/repetitions for i in range(6)]
        print(name, round(2125000/sum(ms),3), round(min(float(r["gen_tps"]) for r in g),3),
              sum(float(r["sm_mhz"]) for r in g)/len(g), min(int(r["free"]) for r in g)/2**20,
              *[round(t, 2) for t in ms])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["export"]:
        validate(["v53-both", *SAVED])
        export_saved(TABLE, SAVED)
    elif sys.argv[1:] == ["fixed"]:
        validate(BASE + LIVE)
    elif sys.argv[1:] == ["agent"]:
        validate_agent()
    elif sys.argv[1:] == ["pacing"]:
        from pacing47 import export
        validate(BASE + LIVE)
        validate_agent()
        export(LIVE + AGENT[1:], B / "v54-pacing.csv")
    elif sys.argv[1:] == ["prefill"]:
        from check45 import prefill
        prefill(BASE + LIVE)
    elif sys.argv[1:] in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if sys.argv[1:] == ["fixed-widths"] else LIVE + AGENT)
    elif sys.argv[1:]:
        raise SystemExit("unknown audit")
    if sys.argv[1:] in ([], ["export"]):
        report()
