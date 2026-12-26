# Sharing residual projection weights between positions

The v54 [Nsight Systems comparison](PAGE_BUDGET.md#gpu-timeline) includes an eight-position CUDA graph. In that graph 78 `laneHC` projections occupied 1.08 ms of the 15.51 ms from the first to the last target kernel. Each projection reads 260 rows of 8,192 Q8 weights. The goal was to decode a row once and apply it to two input positions inside a warp.

## Experiment

In the [reference](../src/vector_q8.cuh), neighboring warps work on separate positions. The [paired kernel](../tests/branch_pairs.cuh) keeps separate FP32 accumulators and consumes the same scale, signed byte and activation sequence as the reference. The last pair at width three reads its one valid input twice and stores one result. All positions have the same XOR reduction order. The ordinary engine dispatch is unchanged.

The [harness](../tests/branch_pairs.cu) uses all 40 feed-forward and 38 attention matrices reached after injection, with deterministic FP32 inputs. It tests already packed vectors. Each graph writes 78 disjoint outputs. Every result must be finite and match the control bit for bit after poisoning the destination. A sample times four graph launches with CUDA events and divides by 312 to get microseconds per projection. Each process performs twelve passes in alternating order at each width. Arms 1–11 share a row between two positions. Arms 12–15 retain a position per warp and vary the grid, loads or unrolling. The three-position batch omits arms 14 and 15 because they require an even width.

| Positions | Control A / B, µs | Fastest paired A / B, µs | Extra time A / B |
| ---: | ---: | ---: | ---: |
| 2 | 9.652 / 9.639 | 13.525 / 13.517 | 40.13% / 40.23% |
| 3 | 10.095 / 10.371 | 13.573 / 13.970 | 34.45% / 34.70% |
| 4 | 10.427 / 10.529 | 14.208 / 14.336 | 36.27% / 36.16% |
| 6 | 11.919 / 12.002 | 15.122 / 15.199 | 26.88% / 26.64% |
| 8 | 15.107 / 15.384 | 16.738 / 17.066 | 10.80% / 10.93% |

The table reports the lowest median for any paired arm in each process. The original kernel was faster than every alternative, including the single-position variants. The [1,872 event samples](../benchmarks/v55-branches.csv) cover both processes and every arm that ran.

## Nsight Compute

Three separate captures measured the first feed-forward matrix at width eight. The [counters](../benchmarks/v55-counters.csv) came from 15 profiler passes per kernel with the same executable used for timing.

| Counter | Reference | Paired, arm 3 | Paired with explicit loads, arm 7 |
| --- | ---: | ---: | ---: |
| Threads per block | 256 | 128 | 128 |
| Achieved occupancy | 48.75% | 25.36% | 26.24% |
| Warp instructions | 3,204,544 | 2,314,304 | 2,958,064 |
| Global load sectors | 2,730,011 | 2,429,450 | 2,429,442 |
| DRAM bytes read | 2,542,208 | 2,585,088 | 2,593,920 |
| Long scoreboard stalls | 58.88% | 71.61% | 78.68% |
| Profiled kernel duration | 18.24 µs | 19.55 µs | 27.39 µs |

Arm 3 removed about 28% of the instructions and 11% of global load sectors. The original kernel already reused much of the weight data in cache. DRAM reads changed little. The same 65 × 4 grid now launched half as many warps, giving the GPU fewer alternatives while waiting for loads. Forcing vector loads with higher unrolling in arm 7 made that stall rate worse. Keep the two positions in independent warps.

## Reproduce

From an x64 developer PowerShell with the [model files](../benchmarks/README.md#model-files) installed and the GPU idle, build the optional CUDA test. Run each process separately. Use new labels when retaining earlier logs.

```powershell
cmake -S . -B build/branches55 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/branches55 --target branch_pairs
$bin = 'build/branches55/branch_pairs.exe'
& $bin > results/v55-branches-a.csv
& $bin > results/v55-branches-b.csv
foreach ($m in 0,3,7) {
    $base = "profiles/v55-branches-$m-8"
    (Get-FileHash $bin).Hash.ToLower() > "$base.sha256"
    ncu.bat --profile-from-start off --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__inst_executed_pipe_xu.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export $base $bin $m 8
    if ($LASTEXITCODE) { throw "Profile failed for $m" }
    ncu.bat --import "$base.ncu-rep" --page raw --csv --print-units base > "$base-raw.csv"
}
python tools/branches55.py export
```

Run `python tools/branches55.py` without arguments to check the published tables without the model or GPU.
