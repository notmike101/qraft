# Sharing the output projection across vocabulary rows

[Performance history](PERFORMANCE.md) · [CUDA kernel](../src/tile_head.cuh) · [Timing harness](../tests/signed_head.cu) · [Audit script](../tools/check40.py)

The target has to score all 248,320 token IDs at each verified position. Every output row is a dot product of 2,048 values. The signed Q6_K weights take 417,177,600 bytes. When a batch holds eight positions, those rows all read the same 64 KiB of FP32 activations.

The [v39 Nsight Systems capture](../benchmarks/v40-capture.txt) measured 5.428 ms for four calls to `signedHead`, or about 1.36 ms per verification round. The capture forced width eight and reduced the draft vocabulary to 32,768 rows for profiler space. It had 5,123 kernels over 84.322 ms. The measurement includes tracing overhead. All target rows stayed enabled.

## What changed

The previous kernel assigned one row to a warp. The new one loads an activation vector and uses it for several rows before moving to the next vector. Each lane owns a running sum for every pair of a row and a position. The kernel keeps each row's own scale and computes `(activation * d) * weight` in the original order. Moving the scale to the weight could change the rounding.

The reduction follows the same XOR steps as the earlier kernel. At each step, lanes split ownership of the remaining outputs in half using [finishTile](../src/warp_finish.cuh). Padding the width-three and width-six cases gives a power of two. The extra lanes write nothing. The row groups divide the existing 64-row storage tiles evenly, so the kernel needs no new weight layout, workspace or PCIe transfers. This adapts the engine's [routed down projection](../src/row_down.cuh) and [distributed reductions](REDUCTIONS.md) to the vocabulary matrix.

## Screening on the RTX 3090

The harness uses the checkpoint's actual output weights and deterministic synthetic FP32 inputs. Every candidate has to match the v39 output byte for byte on every logit before timing that width. Each screen checks 5,959,680 logits per variant across six widths. Eight passes alternate ascending and descending order. Each sample times eight launches with CUDA events.

The [first screen](../benchmarks/v40-tile.csv) found that two rows per warp saved 24% at width eight. The [second screen](../benchmarks/v40-more.csv) tried larger groups and different loop orders. A [repeat](../benchmarks/v40-repeat.csv) checked the ranking again. The table gives medians in microseconds. Each column compares against its own control.

| Width | Rows per warp | Arm | Second screen, old → new | Repeat, old → new | Repeat time saved |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 479 → 479 | 490 → 490 | unchanged |
| 2 | 4 | 1 | 622 → 525 | 638 → 536 | 15.9% |
| 3 | 8 | 10 | 694 → 625 | 698 → 630 | 9.8% |
| 4 | 4 | 5 | 854 → 696 | 867 → 700 | 19.3% |
| 6 | 4 | 1 | 1,181 → 886 | 1,186 → 888 | 25.1% |
| 8 | 4 | 2 | 1,596 → 1,053 | 1,715 → 1,099 | 35.9% |

The best scalar variant was within 1% of the control on the second screen. The scalar path stays unchanged. The other choices improved in both runs, although the fastest arm varied at widths two and four. The trial columns in each CSV are width, arm, pass, logit count and microseconds per launch.

### What the counters show

[Nsight Compute](../benchmarks/v40-counters.txt) replayed the width-eight kernels on the same input fixture. The new kernel used more registers, which lowered occupancy. It also issued instructions more frequently and placed less demand on the L1/TEX pipeline. Neither kernel spilled registers. These are single profiled launches.

| Width-eight counter | v39 | Four rows per warp |
|---|---:|---:|
| Duration | 1.40 ms | 0.926 ms |
| Registers per thread | 102 | 166 |
| Achieved occupancy | 30.45% | 23.92% |
| Warp cycles per issued instruction | 6.20 | 3.75 |
| L1/TEX throughput | 77.70% | 34.70% |
| SM throughput | 58.77% | 76.12% |
| DRAM throughput | 32.88% | 49.50% |

Applying the repeat medians to [previously recorded widths](../benchmarks/v39-session-widths.csv) suggests a saving of 256 µs per round on the fixed task and 74 µs in the four-turn investigation. This is a projection from isolated timings. The two workloads have different width distributions.

## Integrated checks

At the restored 150K checkpoint, the target matched 5,959,680 logits at each of six widths (35,758,080 total). The rollback test passed 29 rejection cases, checked 66,181,120 bytes of state and compared 7,201,280 logits on divergent continuations. Expert eviction and reload tests checked 89,898 weight planes over 29,966 forced loads.

## Generation at 150K

The [saved-prefix screen](../benchmarks/v40-saved.txt) used the same executable for four unprofiled processes. The six replies per process produced 2,131 visible tokens with 545 target rounds. In control, candidate, candidate, control order, the rates were 276.66, 283.68, 283.79 and 279.74 tok/s. Pooling by streaming time gives 278.19 for the control and 283.74 for the tiled head. Both orders favored the change.

The [two independent fresh starts](../benchmarks/coding150k.csv) used 65,536 draft rows, all 248,320 target rows and the same 512-position reserve. Each fresh process ran seeds 16 through 21 once, restoring its computed prefix for the last five requests. The two processes reached 278.05 and 277.68 tok/s. Together they streamed 4,250 visible intervals in 15.295 seconds, a gain of **1.53%** over v39 and **82.00%** over v4-slim.

| Seed | v39 pooled tok/s | v40 start A | v40 start B | Intervals per round | Observed ms/round | Budget for 300 tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 16, fresh | 252.81 | 254.11 | 255.00 | 3.752 | 14.741 | 12.508 |
| 17 | 261.28 | 265.32 | 264.44 | 3.468 | 13.091 | 11.559 |
| 18 | 283.41 | 288.33 | 289.73 | 4.193 | 14.506 | 13.976 |
| 19 | 278.37 | 283.13 | 282.38 | 3.773 | 13.345 | 12.578 |
| 20 | 266.94 | 273.36 | 271.33 | 3.832 | 14.069 | 12.772 |
| 21 | 331.24 | 337.82 | 336.75 | 5.173 | 15.338 | 17.244 |

The budget assumes the same number of rounds. Divide first-to-last token intervals by target rounds and multiply by 1,000/300 to obtain the last column. Seed 16 has the largest average shortfall at 2.23 ms per round. Seed 17 has the tightest budget. Seed 21 spends the most time per round but commits enough tokens to clear the floor on both starts.

All 4,262 visible IDs, rendered bytes and EOS stops matched v4-slim. Relative to v39 the verification schedules, accepted proposals, rollbacks, expert fills and KV requests matched too. The existing assertion failure for seed 17 and failed fractional probes for seeds 17, 19 and 20 remain. Output parity here covers these fixtures only.

The [width breakdown](../benchmarks/v40-widths.csv) attributes 154.15 ms of the 239.57 ms difference in target verification to width eight over both starts. Overall streaming time fell by 233.32 ms. The per-round saving in verification was about 220 µs. Other phases, clock variation and the end of generation affect total elapsed time. [Round costs](../benchmarks/v40-cost.txt) include the work to detect EOS.

## Prefill, memory and PCIe

The new kernel runs after prefill. [Fresh prefill](../benchmarks/v40-prefill.csv) averaged 157.62 s compared with 157.24 s on v39. Each version scheduled 52 bank uploads totaling 25.30 GB during each prefill. Mean first-token time rose from 158.57 to 158.95 s, excluding roughly nine seconds to load the model. The two fresh requests delivered 2.37 tok/s including their initial waits.

Both starts requested 1.957 GB of expert data and 0.773 GB of KV data each during generation. These quantities count requested payload. [Device measurements](../benchmarks/v40-host.txt) sampled median receive rates of 446 and 416 MiB/s during generation, with PCIe Gen3 ×8 under load. GPU utilization medians were 100% during prefill and 98% during generation. Host activity averaged about one logical core during generation and reached about eight while loading.

Both processes peaked at 22.32 GiB dedicated and 23.07 GiB shared in sampled WDDM counters. Shared allocations include mapped host backing. These peaks alone cannot diagnose paging. CUDA reported 748 MiB free at eleven response boundaries and 693.69 MiB at the last one. All twelve exceeded the 640 MiB check. End-of-response measurements can miss intermediate lows.

## Four-turn coding investigation

Using the same executable as both fixed runs, the agent read a 192,574-token history spanning 74 source files. It reviewed expert eviction behavior, interpreted traffic measurements, calculated a speed bound and prepared a handoff. Tool output and its own answers brought the session to 199,194 tokens. [All four replies](../benchmarks/sessions.csv) matched v39 in token IDs, rendered text, checks and stop conditions. The first answer reached the 1,536-token cap and retained a calculation error.

| Measure | v39 | v40 |
|---|---:|---:|
| Fresh prefill | 212.19 s | 212.09 s |
| Median follow-up first token | 1.97 s | 1.98 s |
| Four-turn visible generation | 170.13 tok/s | 170.82 tok/s |
| Follow-ups including time to first token | 130.74 tok/s | 131.21 tok/s |
| Time streaming 4,511 token intervals | 26.514 s | 26.408 s |
| Target verification | 22.148 s | 22.028 s |

The recorded gain was 0.40%, or 106 ms across four replies. One session per build leaves timing variability unresolved. The whole v40 process took 257.88 seconds including model startup and prefill. It emitted 4,515 visible tokens, or 17.51 tok/s over that full duration.

[Widths one and two](../benchmarks/v40-session-widths.csv) accounted for 1,886 of 2,497 rounds. Only 39 used width eight. The agent occupied the unchanged scalar path for 1,159 rounds and requested 24.68 GB of expert weights plus 3.40 GB of KV pages. Both versions recorded the same 11,816 expert misses, 415,384 KV misses and 2,017 accepted proposals. The minimum reported free VRAM was 860 MiB.

With the local history archives and the same build, the agent launcher accepts `-Case cache -Tag tile -TileHead -Candidate build/live40/spec150.exe`. Choose a new tag for a repeat. The [benchmark guide](../benchmarks/README.md) explains how the input history is assembled and what is available outside the original workstation.

## Reproduction

From the repository root, run `python tools/check40.py` to check all 1,872 timing samples and reproduce the estimates with the Python standard library. Run `python tools/check40.py timing` for the integrated verification costs. To time the kernels locally with the [model files](../benchmarks/README.md#model-files), build these targets in a configured CUDA build directory.

```powershell
cmake --build build --parallel 2 --target tile_head fast_head blockcost spec150
.\build\tile_head.exe
.\build\fast_head.exe
.\build\blockcost.exe --tile-head-profile
.\build\blockcost.exe --tile-head-rollback
```

The block tests and Systems trace use local saved-prefix archives. The Compute captures require only the output weight fixture and profiler access. Supply unused labels for new runs.

```powershell
.\tools\profile19.ps1 -Arm v39-shift -Label v40-wide32 -WidthEight
$sections = '--section','SpeedOfLight','--section','LaunchStats','--section','Occupancy','--section','WarpStateStats','--section','MemoryWorkloadAnalysis'
ncu.bat --profile-from-start off --kernel-name-base function --kernel-name signedHead --launch-count 1 @sections --export profiles/v40-head build/tile_head.exe --profile
ncu.bat --profile-from-start off --kernel-name-base function --kernel-name tileHead --launch-count 4 @sections --export profiles/v40-tile build/fast_head.exe --profile
```

For real generation use the [fixed 150K protocol](../benchmarks/README.md#fixed-150k-experiment). Add `--tile-head` to the [v39 arguments](../benchmarks/v39-args.json) for the new path. Remove that switch to restore the control. The ordinary text CLI and the v4-slim fallback are unchanged.
