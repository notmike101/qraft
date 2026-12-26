"""Audit the exact four-position Q8 test and its Nsight Compute captures."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read
from projections58 import METRICS

BINARY = "d38dbc63c75dd80e79d160dca00845f264d6bd7c55d6e7786662c97c1328bcbf"
SHAPES = {
    "blk.0.attn_qkv_gate.weight": ("gdn", 2048, 12288),
    "blk.3.attn_q.weight": ("qsa", 2048, 8192),
    "blk.0.ssm_out.weight": ("out", 4096, 2048),
}
SEEDS = range(60, 64)
STAGES = ("staticPrompt", "zipPositions", "zippedPrompt")
COUNTERS = dict(METRICS,
    dram_pct="dram__throughput.avg.pct_of_peak_sustained_elapsed",
    l2_read="lts__t_sectors_op_read.sum",
    long_scoreboard_pct="smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    math_throttle_pct="smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    fma_pct="sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active")


def save(name, rows):
    with (B / f"v60-{name}.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def binary(base):
    meta = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert digest(Path(meta["Path"]).read_bytes()) == meta["Hash"].lower() == BINARY


def export():
    trials, metrics = [], []
    for seed in SEEDS:
        base = Path(f"results/v60-zip-{seed}")
        binary(base)
        rows = read(base.with_suffix(".csv"))
        assert all(int(r["seed"]) == seed for r in rows)
        trials.extend(rows)
    for key, (tag,n,m) in SHAPES.items():
        base = Path(f"profiles/v60-zip-{tag}")
        binary(base)
        assert json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig")) == ["60",key,"6"]
        units, *rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"] == "ns"
        assert len(set(r["Process ID"] for r in rows)) == 1
        for stage, r in zip(STAGES, rows, strict=True):
            assert stage+"<" in r["Kernel Name"] and r["CC"] == "8.6"
            if stage == "zippedPrompt":
                assert f"zippedPrompt<{n}, 4, 4, 16, 4, 3, 0>" in r["Kernel Name"]
            metrics.append(dict(key=key, kernel=stage, grid=r["Grid Size"], block=r["Block Size"],
                                **{k:r[name].replace(",","") for k,name in COUNTERS.items()}))
    save("zip",trials)
    save("compute",metrics)


def check():
    groups = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    seen = set()
    for row in read(B/"v60-zip.csv"):
        key = row["key"]
        _, n, m = SHAPES[key]
        assert (int(row["n"]),int(row["m"])) == (n,m)
        batch, seed, j, arm = (int(row[k]) for k in ("batch","seed","pass","arm"))
        assert batch in (240,256) and seed in SEEDS and 0 <= j < 8 and 0 <= arm < 14
        assert int(row["exact"]) == m*batch and float(row["us"]) > 0
        serial = key,batch,seed,j,arm
        assert serial not in seen
        seen.add(serial)
        groups[key,batch][arm][seed,(seed+j)%2].append(float(row["us"]))
    assert len(seen) == len(SHAPES)*2*len(SEEDS)*8*14
    metrics = read(B/"v60-compute.csv")
    assert len(metrics) == 3*len(SHAPES)
    for key, (_,n,m) in SHAPES.items():
        for batch in (256,240):
            arms = groups[key,batch]
            times = {a:{k:median(v) for k,v in cells.items()} for a,cells in arms.items()}
            change = {a:[100*(1-t/times[0][k]) for k,t in values.items()] for a,values in times.items()}
            best = max(change, key=lambda a:median(change[a]))
            assert best == 6 and min(change[6]) > 0
            print(key, batch, "control and arm 6 us", *(round(median(times[a].values()),2) for a in (0,6)),
                  "median and worst savings %", round(median(change[6]),2), round(min(change[6]),2))
            print("median % saved, arms 1-13", [round(median(change[a]),2) for a in range(1,14)])
        parts = [r for r in metrics if r["key"] == key]
        assert tuple(r["kernel"] for r in parts) == STAGES
        assert [r["block"] for r in parts] == ["(128, 1, 1)", "(256, 1, 1)", "(128, 1, 1)"]
        assert parts[1]["grid"] == str((n//256,64,1)) and parts[2]["grid"] == str((4,16,m//64))
        assert all(0 < float(r["fma_pct"]) <= 100 and int(r["local_ld"]) == 0 for r in parts)
        assert all(float(r[k]) >= 0 for r in parts for k in COUNTERS)
        print("launch times us", [int(r["elapsed_ns"])/1000 for r in parts],
              "instructions before and after", parts[0]["inst"], sum(int(r["inst"]) for r in parts[1:]))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("enable assertions and optionally export from local archives")
    if sys.argv[1:]:
        export()
    check()
