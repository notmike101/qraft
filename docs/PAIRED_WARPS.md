# Can separate warps speed up the gate and up projections?

[Results](PERFORMANCE.md) · [Kernel](../tests/paired_gate.cuh) · [All samples](../benchmarks/v45-gates.csv) · [Offline check](../tools/gate45.py)

**Keep both products in one warp on this RTX 3090.** The [v44 Nsight Systems trace](../benchmarks/v44-traces.txt) showed 14.063 ms in 160 resident gate launches over four width-eight rounds. Each warp in the existing kernel loads one activation and uses it for two separate FP32 accumulators. Giving each product a warp might reduce register pressure. It also makes both warps load the same activation. The gate warp writes its scalar results to shared memory and the up warp reads them after a block barrier.

## Replaying real routed inputs

Two processes restored the 150,000-token checkpoint. At offsets 24 and 96 we captured widths 4, 6 and 8 across 24 Q4_K and 16 Q5_K layers. We used the v43 panel path so all routes were available to each replay, including experts that had to be fetched. Every variant matched all 4,608 used outputs per layer and position bit for bit. The check poisons the destination first. It includes the shared expert and repeated routes.

CUDA events measured three graph launches per sample. Each of eight passes ran the 14 arms in alternating forward and reverse order. The table gives the median per layer for each shape, averaged across offsets and weighted by the v44 round counts of 86, 79 and 147. Arm 0 is the existing kernel. The other arms vary block size, register limits, unrolling, warp order and final reduction.

| Process | Format | One warp, µs | Fastest pair, µs | Arm | Extra time |
|---|---|---:|---:|---:|---:|
| A | Q4_K | 86.463 | 108.630 | 3 | 25.64% |
| B | Q4_K | 83.801 | 104.374 | 3 | 24.55% |
| A | Q5_K | 90.738 | 112.242 | 13 | 23.70% |
| B | Q5_K | 86.989 | 107.195 | 3 | 23.23% |

## Nsight Compute

These are separate captures of the second matching Q4_K kernel in the width-eight replay at offset 24. The grid went from 128 × 68 to 256 × 68 blocks of 128 threads. Both used 64 registers per thread. Arm 3 used adjacent warps and fully unrolled each projection.

| Counter | Arm 0 | Arm 3 |
|---|---:|---:|
| Achieved occupancy | 60.62% | 60.91% |
| Executed warp instructions | 34,873,856 | 42,225,152 |
| L1/TEX global load sectors | 12,658,109 | 21,477,440 |
| L1/TEX local load sectors | 0 | 0 |
| L1/TEX hit rate | 87.13% | 92.40% |
| L2 hit rate | 15.25% | 15.45% |
| DRAM read, decimal MB | 52.87 | 52.94 |
| Barrier stalls per active warp | 0% | 4.15% |
| Profiled duration, µs | 90.46 | 113.06 |

The second read usually hit in cache. DRAM bytes changed by less than 0.2%, while global load sectors rose 69.7% and instruction count rose 21.1%. The extra work and synchronization bought almost no occupancy. The experiment stays in a separate test executable. No generation speedup or PCIe saving is attributed to it.

## Reproduce

Run `python tools/gate45.py` from the root to audit the 2,688 checked-in samples. For a local capture, prepare the [150K fixture](../benchmarks/README.md) and use a configured Release build in an x64 Developer PowerShell. Use a new name for each capture.

```powershell
cmake --build build --target paired_gate
.\build\paired_gate.exe --expert-panels
$metrics = 'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,dram__bytes_read.sum,smsp__inst_executed.sum,smsp__warp_issue_stalled_barrier_per_warp_active.pct'
foreach ($arm in 0,3) {
    $env:Q4_PROFILE_ARM = "$arm"
    $kernel = if ($arm) { 'pairedGate' } else { 'tiledGate' }
    ncu.bat --profile-from-start off --kernel-name-base function --kernel-name $kernel --launch-skip 1 --launch-count 1 --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --metrics $metrics --export "profiles/v45-pair$arm" .\build\paired_gate.exe --expert-panels-profile
}
Remove-Item Env:Q4_PROFILE_ARM
```
