# Broadcasting Q4_K and Q5_K scales inside an expert warp

[Gate implementation](../src/dual.cuh) · [Replay](../tests/gate_tiles.cu) · [All samples](../benchmarks/v50-scale.csv) · [Recalculate](../tools/gate50.py)

**Keep the existing gate kernel.** The [adaptive v49 profile](VERIFY_COSTS.md) put the routed gate and up products first by summed kernel duration. A warp computes both products for one channel. All lanes need the same scale and minimum for each group of 32 codes. The existing kernel converts those coefficients independently in each lane.

For each block of 256 weights, the experiment assigns 16 lanes to the gate and 16 to the up projection. Each half computes eight scales and eight minima. A shuffle distributes each coefficient to all 32 lanes. Multiplying a half by a six-bit integer and a five-bit code needs at most 22 significant bits. FP32 can represent this product exactly before the subtraction. To convert the unsigned codes, the kernel sets the FP32 exponent so that a code shifted by *h* bits represents its value plus 2^(23−h), then subtracts this offset. The Q5_K decoder handles the two codes that use the side byte separately.

## Output and cost

Two processes restored the 150K snapshot. At offsets 24 and 96, each captured verification widths four, six and eight from all 40 layers. The test poisoned the destination and compared the 4,608 active gate outputs per position and layer, including the shared expert. All 14 arms matched every byte. Each timed sample covers three graph launches with CUDA events. Eight passes alternate the order. The table averages medians across offsets, weighting the widths by the 61, 80 and 158 rounds in one v49 start.

| Format | Process | Original µs/layer | Arm 2 µs/layer | Fastest alternative | Extra time |
| --- | --- | ---: | ---: | --- | ---: |
| Q4_K | A | 82.56 | 123.18 | Arm 11 | 47.32% |
| Q4_K | B | 80.07 | 119.46 | Arm 11 | 48.29% |
| Q5_K | A | 87.73 | 126.93 | Arm 1 | 43.44% |
| Q5_K | B | 84.57 | 121.18 | Arm 12 | 42.77% |

The control uses mode 17. Arms 1–6 vary coefficient conversion, code extraction and warp layout. Arms 7–13 change unrolling and the minimum blocks per SM. None won a single comparison by process, offset, width and format. These experiments only affect the replay target.

## Why fewer instructions took longer

Nsight Compute sampled the second matching Q4_K launch at width eight. Both kernels used a 128 × 68 grid of 128-thread blocks with 64 registers per thread, zero local load sectors and about 60% occupancy. The second arm uses the same launch geometry and loop unrolling as the control.

| Metric | Control | Arm 2 |
| --- | ---: | ---: |
| Instructions executed | 34,873,856 | 33,716,224 |
| DRAM read | 52.83 MB | 52.93 MB |
| MIO throttle stalls per active warp | 0.78% | 46.95% |
| Long scoreboard stalls per active warp | 34.00% | 11.18% |
| Warp cycles per instruction issued | 9.92 | 15.27 |
| L1/TEX throughput | 63.91% | 96.98% |
| Profiled duration | 93.28 µs | 131.65 µs |

The memory input/output instruction queue filled much more often with the shuffles. DRAM traffic barely changed. This rules out further unroll tuning of this approach as a promising next step on the measured RTX 3090. The two sampled launches explain a bottleneck. Use the unprofiled replay above to compare performance.

## Reproduce

Run the [build and model setup](../benchmarks/README.md) first. These CUDA tests require the local prefix fixture. The Python summary only needs the published samples.

```powershell
cmake --build build --target lane_scale
.\build\lane_scale.exe --expert-panels
python tools/gate50.py
$metrics = 'dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__inst_executed_pipe_xu.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum'
foreach ($arm in 0,2) {
    $env:Q4_PROFILE_ARM = "$arm"
    ncu.bat --profile-from-start off --kernel-name-base function --kernel-name tiledGate --launch-skip 1 --launch-count 1 --metrics $metrics --section SpeedOfLight --section LaunchStats --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --export "profiles/v50-scale$arm" .\build\lane_scale.exe --expert-panels-profile
}
Remove-Item Env:Q4_PROFILE_ARM
```
