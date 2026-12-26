# Expert down projection at 150K

[Measured samples](../benchmarks/v54-packed.csv) · [Row group samples](../benchmarks/v54-lean.csv) · [Profiler counters](../benchmarks/v54-counters.csv) · [Replay check](../tools/gate54.py)

The [v53 integrated graph captures](SHORT_GATES.md#integrated-cuda-graphs) spent about 4.73 ms on expert down projections in four verification rounds. The down projection reads the 512 activations produced by each selected expert. The experiment tested two ways to reduce the cost of those reads and the registers needed to work on several positions at once. **The v53 dispatch remains in use.**

## Protocol

Each [replay](../tests/gate_tiles.cu) restores the 150K prefix and runs the target for 24 or 96 positions before recording one batch. The replay freezes the weights, activations, selected slots, peer groups, routed and shared outputs of all 40 layers. A route used by several positions can reuse weights. Each position still gets contributions from all eight routed experts and the shared expert.

The reference is the current [panel down dispatch](../src/panel_down.cuh). The destination is filled with invalid bytes before each comparison. All variants matched all 18,432 active FP32 outputs per position and layer byte for byte. Each experiment ran twice, each time covering widths 2, 3, 4, 6 and 8, both offsets and the two down weight formats. Eight passes alternated the order of 14 arms. A CUDA event sample covers three graph replays for one format. That gives 4,480 timing samples per experiment.

Numbers below are microseconds per layer. For each batch width the analysis averages the two offset medians. The final average weights the widths by 69, 80, 61, 80 and 158 verification rounds from the [v53 schedule](../benchmarks/v53-fixed-widths.csv). The 70 scalar rounds use a different kernel. Compare variants within each executable. Clock differences across builds can exceed the small gains here.

## Vector input experiment

A warp reads 16 activation values per lane for each selected position. The test packs each group of four reads into adjacent values and issues an explicit 128-bit load. The shared expert keeps its existing layout. Arms 1 through 6 get prepared inputs. Arms 7 through 12 repeat them with the cost of packing included. Arm 13 changes signed scale extraction on Q6_K.

| Format | Run | Control | Same settings, vector loads | Best with packing | Difference with packing |
| --- | --- | ---: | ---: | ---: | ---: |
| Q5_K | A | 37.592 | 37.133 | 38.095 | +1.34% |
| Q5_K | B | 37.669 | 37.167 | 38.094 | +1.13% |
| Q6_K | A | 39.349 | 39.889 | 41.268 | +4.88% |
| Q6_K | B | 38.976 | 39.528 | 40.964 | +5.10% |

On Q5_K, prepared arm 3 won at widths four, six and eight across both runs and offsets, saving 2.61% and 2.70% when weighted over all five widths. It also changes grouping, so arm 1 is the direct test of the loads. A future implementation could have the preceding gate write that layout directly. It would have to change both the resident and the cold gate, and measure the cost of the stores. On Q6_K, prepared arm 1 already lost 1.37% and 1.42%.

### Nsight Compute

The profiler recorded the second Q6_K layer in a six-position replay, after 16 Q5_K launches. Both kernels used 96 registers per thread with a 128 × 50 grid of 128-thread blocks.

| Metric | Control | Prepared arm 1 |
| --- | ---: | ---: |
| Instructions | 15,009,792 | 14,821,888 |
| Global load sectors | 2,938,427 | 2,917,647 |
| Local load sectors | 32,496 | 74,332 |
| DRAM read | 28.93 MB | 28.92 MB |
| Achieved occupancy | 37.04% | 37.61% |
| Long scoreboard stalls | 29.61% | 36.58% |
| Profiled kernel | 51.52 µs | 50.66 µs |

Global load sectors fell less than 1%. The increase in local load sectors and stalls suggests that reducing the number of live accumulators deserves a separate test. The isolated launch ran faster under the profiler. The unprofiled replay across 24 Q6_K layers is the relevant comparison for dispatch.

## Smaller row groups

The [second experiment](../tests/lean_down.cuh) retains the original activation layout. A warp still produces four rows. On a repeated expert it can compute two rows at a time, then revisit the remaining two. The screen also varies unrolling, thread count and whether three routes use a distinct branch. None of the 13 alternatives consistently beat the reference. The fastest challenger by weighted time was arm 1, which kept four rows together. It took 1.25% and 1.31% longer on Q5_K and 0.98% and 0.96% longer on Q6_K. Reducing the live row group adds loop work and can require reloading the same activations.

Neither test changes cache placement, scores, sampling, prefill or the number of experts. These are kernel measurements. There is no new generation rate from either screen.

## Reproduce

Run the offline checks with Python assertions enabled from the repository root.

```powershell
python tools/gate54.py
python tools/trace54.py
```

With the [development tools and local fixtures](../benchmarks/README.md), use fresh labels or preserve previous results before recording. The replay needs the model files and local saved-prefix checkpoint.

```powershell
cmake -S . -B build/gates54 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/gates54 --parallel 2 --target packed_down lean_down
foreach ($kind in 'packed','lean') {
    $bin = "build/gates54/${kind}_down.exe"
    foreach ($trial in 'a','b') {
        $log = "results/v54-$kind-$trial.log"
        if (Test-Path $log) { throw "Existing $log" }
        (Get-FileHash $bin).Hash > "$log.sha256"
        & $bin --expert-panels *> $log
        if ($LASTEXITCODE) { throw "Replay failed $log" }
    }
}
python tools/gate54.py export
$old = $env:Q4_PROFILE_ARM
try {
    foreach ($arm in 0,1) {
        $env:Q4_PROFILE_ARM = "$arm"
        $base = "profiles/v54-packed$arm-skip17"
        $bin = 'build/gates54/packed_down.exe'
        (Get-FileHash $bin).Hash > "$base.sha256"
        ncu.bat --profile-from-start off --kernel-name-base function --kernel-name panelDown --launch-skip 17 --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__inst_executed_pipe_xu.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export $base $bin --expert-panels-profile
        if ($LASTEXITCODE) { throw "Profile failed $base" }
        ncu.bat --import "$base.ncu-rep" --page raw --csv --print-units base > "$base-raw.csv"
    }
} finally {
    $env:Q4_PROFILE_ARM = $old
}
python tools/trace54.py export
```
