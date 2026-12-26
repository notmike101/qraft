"""Validate Nsight Systems graph nodes and Nsight Compute counters for the input replay."""
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

BIN = Path("build/gates53/input_gate.exe")
B = Path("benchmarks")
P = Path("profiles")


def systems(arm, digest):
    tag = "v53-graph" + str(arm)
    meta = json.loads((P / (tag+".hash")).read_text(encoding="utf-8-sig"))
    assert digest == meta["Hash"].lower() and Path(meta["Path"]).name == BIN.name
    db = sqlite3.connect((P / (tag+".sqlite")).resolve().as_uri()+"?mode=ro", uri=True)
    try:
        cmd, = db.execute("SELECT value FROM META_DATA_CAPTURE WHERE name='PROCESS_0:COMMAND'").fetchone()
        assert Path(cmd).name == BIN.name
        events = list(db.execute("""SELECT s.value,r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cudaGraphLaunch%'
            OR s.value LIKE 'cudaProfilerStart%' ORDER BY r.start"""))
        # The first replay of Q5_K checks correctness inside the Q4_K capture window.
        # Take only the replay immediately following each cudaProfilerStart.
        assert [e[0].split('_')[0] for e in events] == [
            "cudaProfilerStart", "cudaGraphLaunch", "cudaGraphLaunch", "cudaProfilerStart", "cudaGraphLaunch"]
        for index, q, n in ((1, 12, 24), (4, 13, 16)):
            kernels = list(db.execute("""SELECT s.value,k.start,k.end,k.gridX,k.gridY,k.blockX
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
                WHERE k.correlationId=? ORDER BY k.start""", (events[index][1],)))
            gates = [r for r in kernels if r[0].startswith("void tiledGate")]
            pack = [r for r in kernels if r[0].startswith("packInputs")]
            assert len(gates) == n and len(pack) == (n if arm else 0)
            assert len(kernels) == len(gates)+len(pack)
            assert all(r[0].startswith(f"void tiledGate<(int){q},") and
                       r[0].split("(bool)", 1)[1][0] == str(int(bool(arm))) and
                       r[3:] == (128, 68, 128) for r in gates)
            if arm:
                assert kernels[::2] == pack and all(r[3:] == (4, 8, 128) for r in pack)
            assert all(a[2] < b[2] for a, b in zip(kernels, kernels[1:]))
            # CUDA activity timestamps can overlap slightly, even on one stream.
            overlap = sum(max(0, a[2]-b[1]) for a,b in zip(kernels, kernels[1:]))
            yield dict(arm=arm, format=q, layers=n, gate_ns=sum(z-a for _,a,z,*_ in gates),
                       pack_ns=sum(z-a for _,a,z,*_ in pack), overlap_ns=overlap,
                       span_ns=kernels[-1][2]-kernels[0][1],
                       sha256=digest)
    finally:
        db.close()


METRICS = {
    "duration_ns": "gpu__time_duration.sum",
    "registers": "launch__registers_per_thread",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram_read_bytes": "dram__bytes_read.sum",
    "instructions": "smsp__inst_executed.sum",
    "global_load_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "local_load_sectors": "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l1_throughput_pct": "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "long_scoreboard_pct": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "mio_throttle_pct": "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "lg_throttle_cycles": "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
}


def compute(arm):
    kind = "vector" if arm == 6 else "input"
    with (P / f"v53-{kind}{arm}-raw.csv").open(encoding="utf-8-sig") as f:
        units, row = csv.DictReader(f)
    assert row["Process Name"] == kind+"_gate.exe" and units[METRICS["duration_ns"]] == "ns"
    u = 8 if arm == 6 else 4
    # Initial replays predate the two optional flags for pair-only and vector dispatch.
    name = row["Kernel Name"].split(">")[0]
    prefix = f"void tiledGate<12, 128, 8, {u}, 17, 2, 2, 8, 2, 0, {int(arm != 0)}"
    assert name in (prefix + (", 0" if arm == 6 else ""), prefix + f", 0, {int(arm == 6)}")
    assert row["Grid Size"] == "(128, 68, 1)" and row["Block Size"] == "(128, 1, 1)"
    return dict(arm=arm, **{k: row[v].replace(",", "") for k, v in METRICS.items()})


def report(name, rows):
    path = B / ("v53-" + name + ".csv")
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    with path.open() as f:
        data = list(csv.DictReader(f))
    if name == "nodes":
        assert len(data) == 4 and len({r["sha256"] for r in data}) == 1
        for arm in ("0", "7"):
            part = [r for r in data if r["arm"] == arm]
            assert [(int(r["format"]), int(r["layers"])) for r in part] == [(12, 24), (13, 16)]
            assert all(int(r["span_ns"]) >= int(r["gate_ns"])+int(r["pack_ns"])-int(r["overlap_ns"]) for r in part)
            print("arm", arm, "gate / pack / elapsed ms", *(round(sum(int(r[k]) for r in part)/1e6, 4)
                  for k in ("gate_ns", "pack_ns", "span_ns")))
    else:
        assert [r["arm"] for r in data] == ["0", "1", "6"]
        for metric in METRICS:
            print(metric, *(float(r[metric]) for r in data))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--export"]):
        raise SystemExit("enable assertions and use no arguments or --export")
    nodes, counters = [], []
    if sys.argv[1:]:
        sha = hashlib.sha256(BIN.read_bytes()).hexdigest()
        nodes = [r for arm in (0, 7) for r in systems(arm, sha)]
        counters = [compute(arm) for arm in (0, 1, 6)]
    report("nodes", nodes)
    report("counters", counters)
