"""Replay the matched restored experiment and the four complete seed-17 graph traces."""
from collections import Counter
import csv
from pathlib import Path
import re
import sys

from check57 import B, EXE, FLAGS, OLD
from compare16 import process, signatures
from compare18 import compare, histogram
from prices56 import WIDTH, WCOL, write
from reply55 import capture, target_rounds

SAVED = B / "v57-restored.csv"
TABLE = B / "v57-reply.csv"
CASES = ["base", "packed", "packed2", "base2"]
RUNS = ["reference", *CASES]


METRICS = ("smsp__inst_executed.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
           "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum", "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
           "dram__bytes_read.sum", "dram__bytes_write.sum", "launch__registers_per_thread",
           "gpu__time_duration.sum")
COMBINE = B / "v57-combine.csv"


def counters():
    with Path("profiles/v57-combine-raw.csv").open(encoding="utf-8-sig") as f:
        units, *rows = csv.DictReader(f)
    assert units["gpu__time_duration.sum"] == "ns" and len(rows) == 4
    for i, row in enumerate(rows):
        assert (row["Grid Size"], row["Block Size"]) == ("(16, 8, 1)", "(256, 1, 1)")
        assert f"combine<{i // 2}, {i % 2}>" in row["Kernel Name"]
        yield dict(width=8, packed=i // 2, parallel=i % 2,
                   **{k: int(row[k].replace(",", "")) for k in METRICS})


def check_counters():
    data = read(COMBINE)
    assert len(data) == 4
    for i, row in enumerate(data):
        assert (int(row["width"]), int(row["packed"]), int(row["parallel"])) == (8, i // 2, i % 2)
        assert int(row[METRICS[3]]) == 0 and all(int(row[k]) >= 0 for k in METRICS)
    for raw, warp in (data[:2], data[2:]):
        assert int(warp[METRICS[2]]) == int(raw[METRICS[2]])
        for key in (METRICS[0], METRICS[1], METRICS[-1]):
            assert 0 < int(warp[key]) < int(raw[key])


def restored():
    labels = ["v57-" + tag for tag in RUNS]
    compare(labels, ignore=FLAGS, draft_rows=dict.fromkeys(labels, 26624))
    ref, old = process(labels[0])
    fields = ("widths_123468 ", "expert_cache ", "kv_misses=", "bank_steps=")
    for label in labels:
        root, meta = process(label)
        assert meta["sha256"] == (OLD if root == ref else EXE)
        assert meta["args"][1:] == old["args"][1:] + (FLAGS if "packed" in label else [])
        assert signatures(root, fields) == signatures(ref, fields)
        with (root / "timings.csv").open() as f:
            rows = list(csv.DictReader(f))
        histogram(root, rows)
        for row, line in zip(rows, signatures(root, "widths_123468 "), strict=True):
            yield dict(label=label, **row, **dict(zip(WCOL, line.split()[1:], strict=True)), sha256=meta["sha256"])


def diagnostic():
    """Export per-reply checks separately so diagnostic timing cannot enter qualification."""
    import hashlib
    ref, old = process("v57-packed")
    root, meta = process("v57-checked")
    assert meta["sha256"] == EXE == old["sha256"]
    assert meta["args"][1:] == old["args"][1:] + ["--check-selector", "--check-list"]
    for key in ("prompt_ids ", "generated_ids ", "widths_123468 ", "kv_misses=", "bank_steps="):
        assert signatures(root, key) == signatures(ref, key)
    assert (root / "out.txt").read_bytes() == (ref / "out.txt").read_bytes()
    scores = [int(line.split("=")[1]) for line in signatures(root, "compared_selector_scores=")]
    checked = [int(line.split("=")[1]) for line in signatures(root, "verified_candidates=")]
    previous = 0
    for i, (count, cumulative, tokens) in enumerate(zip(checked, scores, signatures(root, "generated_ids "), strict=True)):
        yield dict(seed=i+16, shortlist_entries=count, selector_scores=cumulative-previous,
                   output_ids_sha256=hashlib.sha256(" ".join(tokens.split()[1:]).encode()).hexdigest())
        previous = cumulative


def check_diagnostic():
    rows = read(B / "v57-checks.csv")
    live = [r for r in read(B / "coding150k.csv") if r["build"] == "v57" and r["start"] == "A"]
    assert len(rows) == len(live) == 6
    for row, ref in zip(rows, live, strict=True):
        assert (row["seed"], row["output_ids_sha256"]) == (ref["seed"], ref["output_ids_sha256"])
        rounds = int(ref["rounds"])
        assert int(row["shortlist_entries"]) == (rounds + int(ref["proposals"])) * 485 * 4
        assert int(row["selector_scores"]) == rounds * 7 * 16


def extract(tag):
    arm = "v57-" + tag.removesuffix("2")
    root, ref = process(arm)
    path = Path("profiles", f"v57-full17-{tag}")
    log, sha, ranges, calls, kernels = capture(path, arm, 26624, 127)
    capacity = int(re.search(r"expert_cache .*?capacity=(\d+)", log)[1])
    assert sha == ref["sha256"] and signatures(root, "widths_123468 ")[0] in log
    assert len(ranges) == 127
    graphs = {r[3] for r in kernels if r[2] == "candidates"}
    nodes = iter(k for k in kernels if k[3] in graphs)
    for row in target_rounds(ranges, calls, kernels):
        elapsed, counts = Counter(), Counter()
        for _ in range(row["nodes"]):
            start, end, name, *_ = next(nodes)
            counts[name] += 1
            elapsed[name] += end - start
        assert counts["gated"] == 30 and counts["combine"] == 10
        assert counts["mixRows"] + counts["blockMix"] == (80 if row["width"] > 1 else 78)
        yield dict(capture=tag, **row, slots=capacity, events=len(kernels), packs=counts["packInputs"],
                   pack_ns=elapsed["packInputs"], mix_ns=elapsed["mixRows"] + elapsed["blockMix"],
                   gated_ns=elapsed["gated"], combine_ns=elapsed["combine"],
                   output_ns=sum(elapsed[k] for k in ("splitOutput", "panelQ8", "verifyMatrix", "outputProjection")),
                   sha256=sha)
    assert next(nodes, None) is None


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def report():
    check_counters()
    check_diagnostic()
    saved = read(SAVED)
    assert len(saved) == 30
    by_tag = {}
    for tag in RUNS:
        group = [r for r in saved if r["label"] == "v57-" + tag]
        assert [int(r["seed"]) for r in group] == list(range(16, 22))
        assert all(r["sha256"] == (OLD if tag == "reference" else EXE) for r in group)
        stable = "seed visible eos rounds proposals accepted rollbacks fallbacks bank_steps misses link_bytes kv_misses kv_link_bytes".split() + WCOL
        work = [[r[k] for k in stable] for r in group]
        if tag == "reference":
            expected = work
        assert work == expected and sum(int(r["visible"]) - 1 for r in group) == 2125
        by_tag[tag] = group
        print(tag, "restored tok/s", round(2125000 / sum(float(r["visible_ms"]) for r in group), 4))
    table = read(TABLE)
    assert len(table) == 4 * 127 and {r["sha256"] for r in table} == {EXE}
    timing = "pack mix gated combine input output gate copy busy span target".split()
    print("capture slots packs", *timing, "(ms)")
    for tag in CASES:
        rows = [r for r in table if r["capture"] == tag]
        assert [int(r["step"]) for r in rows] == list(range(127))
        assert len({(r["events"], r["slots"]) for r in rows}) == 1
        assert sum(int(r["nodes"]) for r in rows) < int(rows[0]["events"])
        widths = [int(r["width"]) for r in rows]
        assert [widths.count(w) for w in WIDTH] == [int(by_tag[tag][1][k]) for k in WCOL]
        if tag == "base":
            sequence = widths
        assert sequence == widths
        for r, width in zip(rows, widths):
            assert 0 < int(r["busy_ns"]) <= int(r["span_ns"]) <= int(r["target_ns"])
            packs = 0 if width == 1 else 1 if "packed" in tag else 121 if width >= 4 else 81
            assert int(r["packs"]) == packs
        print(tag, rows[0]["slots"], sum(int(r["packs"]) for r in rows),
              *(round(sum(int(r[k+"_ns"]) for r in rows) / 1e6, 3) for k in timing))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions with no arguments or export")
    if sys.argv[1:]:
        write(B / "v57-checks.csv", list(diagnostic()))
        write(COMBINE, list(counters()))
        write(SAVED, list(restored()))
        write(TABLE, [row for tag in CASES for row in extract(tag)])
    report()
