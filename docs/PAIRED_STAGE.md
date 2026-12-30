# Combining paired down and folded gate projections

[Reproduction](../benchmarks/README.md#v208-combined-routed-replay) · [Code](../tests/group_span.cu) · [Analysis](../tools/paired208.py) · [SM86 fingerprints](../benchmarks/v208-instructions.csv)

Can the [two-stage gate input permutation](GATE_INPUTS.md) still save time with [paired Q6_K multipliers](Q6_PAIRS.md)? The permutation changes the staging write order for the gate inputs and the matching lane exchanges. The down kernel consumes the same activation layout. The potential interaction lies in cache pressure, clocks and the cost of the surrounding kernels.

## Design

Each process replays the original five 6,144-position route spans for eight layers with real packed weights and seeded activations. All three paths build the lists and evaluate every assignment including tails. All 19 production kernels, five gate specializations and the paired down kernel match their prior GPU instruction fingerprints. The code compares the folded gate's activation buffer against the original gate on the same route list. It then checks all 100,663,296 ranked FP32 outputs per strip against the original control. Control generation and validation stay outside timed passes. Memcheck covered layers 2 and 25. Keep the 640 MiB minimum free memory check.

| Arm | Q5_K down layers 2 and 7 | Q6_K down layers 16, 23, 24, 25, 32 and 39 |
| --- | --- | --- |
| 0 | Original | Original |
| 1 | Original again | Unrolled paired down |
| 2 | Folded gate only | Folded gate and unrolled paired down |

Seed 210 starts timed passes in order 0, 1, 2 and seed 211 starts in order 2, 1, 0. All six permutations occur twice per layer and position after warmup. Each CUDA event covers three complete strips. The [2,880 timed events](../benchmarks/v208-strip.csv) remain separate from boundary checks. Within a case, compare the median of 12 events for each arm. The [order splits](../benchmarks/v208-summary.csv) use six events per arm per case. Negative time changes favor the candidate.

## Results

| Comparison | Faster cases | Median time change | Range | Reference first | Candidate first |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paired down vs original | 72/80 | −1.275% | −2.734% to +1.049% | −1.131% | −1.316% |
| Both vs original | 74/80 | −1.411% | −3.009% to +3.032% | −1.382% | −1.417% |
| Both vs paired down | 53/80 | −0.280% | −2.059% to +3.038% | −0.114% | −0.287% |

The combined path improved all 60 Q6_K down cases and 14 of 20 Q5_K down cases. The unchanged Q5_K down comparison between arms 0 and 1 moved −0.007% at the median. The gate permutation on its own is a much smaller gain and has a less consistent sign than the paired down change.

| Gate / down | Both vs original | Seed 210 / 211 | Same endpoint clocks, seed 210 / 211 |
| --- | ---: | ---: | ---: |
| Q4_K / Q5_K | −0.285% | −0.141% / −0.353% | −0.291% / −0.362% |
| Q4_K / Q6_K | −1.902% | −1.926% / −1.847% | −1.909% / −1.790% |
| Q5_K / Q6_K | −1.499% | −1.488% / −1.504% | −1.191% / −1.227% |

The [clock sensitivity](../benchmarks/v208-clocks.csv) compares individual matched events with equal clocks before and after both events. Only 410 of 960 such pairs for arm 2 versus arm 0 meet that condition. Clocks can change between readings. On Q5_K gates with Q6_K down, the incremental gate effect versus arm 1 moved to +0.119% and −0.026% under this filter. Keep all events in the primary comparison.

The [estimated review saving](../benchmarks/v208-weighted.csv) uses complete eight-chunk intervals by gate and down format from the [v147 and v192 traces](../benchmarks/v194-down.csv). Multiply each format's summed interval by its median strip change per seed. Price identical paths on Q5_K down at zero for arm 1 versus 0. Exclude shorter windows. Estimated reductions span 347–366 ms for paired down and 435–466 ms for both. The direct incremental comparison suggests 42–107 ms. Independent medians need not add up. These estimates are smaller than historical between-request variation. There is no change to the qualified configuration.

## Thermal observations

The [read-only samples](../benchmarks/v208-device.csv) cover the later layers of both processes. Sampling began when the last flushed event showed layer 23, approximately every two seconds. Of 95 observations with utilization at least 95%, 82 showed a software thermal slowdown. Fan readings were 98–99% across all 128 samples and the highest reported core temperature was 77.72 °C. Neither hardware thermal slowdown nor external power braking appeared in these samples. This device reported the same 350 W default, current and maximum power limit. The driver did not report memory temperature. The readings cannot identify which sensor triggered the limit. No fan, clock, power or driver settings changed.

## Four-turn review

The v209 build of [spec150](../tests/spec150.cu) enables `--paired-experts down` for the paired Q6_K path and `--paired-experts both` for that path plus folded gate staging. The agent harness passes the same options. Omitting the option selects the original code. Require ordinary `--eight-chunks` without ten-chunk dispatch or the v192 reuse experiment. Six-chunk leftovers and short batches retain the old kernels. The new code borrows the same buffers and stream. It does no speculative scheduling or cache management. The [instruction comparison](../benchmarks/v209-instructions.csv) preserves all 581 kernels from v201 and exactly matches the six screened specializations. Only `both` has the full session audit below.

A new Nsight Systems process started with the 74-file opening from empty state. The [route bytes and draw log](../benchmarks/v209-checks.csv) match v147 byte for byte, including 192,574 × 40 × 8 expert choices. All [four turns](../benchmarks/v209-profile-turns.csv) matched output IDs and rendered text, seeds, stopping points, target draws, cache counts, 2,429 verification rounds, 2,085 accepted proposals of 3,012, and 615 rollbacks. Visible lengths were 1,536, 612, 1,185 and 1,182. The minimum reported free VRAM at a turn boundary was 780.64 MiB. The trace matches all 3,572 ordinal windows by start position, width and quantization formats. Of these, 3,534 used eight chunks and 38 used six.

### Time in the three layer sweeps

These are two separate instrumented runs at different times. The sweeps cover 192,256 tokens. The remaining 318 tokens, loading, tokenization and decoding are outside this table. Individual rows can overlap or be subsets of other rows. The [timeline](../benchmarks/v209-timeline.csv) counts time alone only with one active kernel and no copies or memsets. The [routed intervals](../benchmarks/v209-stages.csv) run from distribution through final down scatter and include gaps.

| Seconds | v147 | v209 | Change |
| --- | ---: | ---: | ---: |
| Eight-chunk Q6_K down, main grid | 9.867 | 9.618 | −0.250 |
| Down kernels summed across routed windows | 16.314 | 16.156 | −0.158 |
| Gate and staging kernels summed | 22.455 | 22.798 | +0.343 |
| Complete routed intervals | 38.836 | 39.020 | +0.185 |
| Routed kernels alone | 38.325 | 38.490 | +0.165 |
| Q8 kernels alone | 70.050 | 71.160 | +1.111 |
| Q8 kernels summed | 71.359 | 72.497 | +1.138 |
| Host to device copies | 3.466 | 3.463 | −0.003 |
| Host to device outside kernel execution | 1.014 | 1.013 | −0.001 |
| All three sweeps | 148.525 | 150.252 | +1.726 |

Routed intervals grew 22, 88 and 74 ms in the early, middle and late sweeps. Among eight-chunk windows, Q4_K gates with Q6_K down saved 33 ms in aggregate. Q5_K gates with Q6_K down added 84 ms and Q4_K gates with Q5_K down added 131 ms. Even the unchanged six-chunk windows slowed by 3 ms. Unchanged Q8 work moved more than the entire projected saving. The [largest projection](../benchmarks/v209-products.csv), 2,048 × 12,288, consumed 30.051 summed seconds. Both sets of sweeps moved 22,337,993,728 host-to-device bytes in 48 copies. About 2.45 seconds of these copies overlapped kernel work in each trace. Copy time outside kernels does not establish how much a different transfer schedule could save.

The [read-only monitor](../benchmarks/v209-device.csv) sampled 88 times, starting about 20 s into the run and ending at process exit. Software thermal slowdown was active in 68 of 70 readings at ≥95% GPU utilization, with median 1,350 MHz SM clock and 99% fan speed in this subset. No hardware thermal or power brake events were sampled. Fan speed reached 100% and the active power limit was already at its supported maximum. Leave hardware unchanged. These samples do not identify a particular sensor or provide a matched v147 clock history. Keep clock sensitivity separate from measured request time.

## Independent requests

The [eight fresh processes](../benchmarks/v209-attempts.csv) used the same v209 executable. The only treatment was enabling both kernels. The review order was candidate, control, control, candidate, with four fixed starts between the two review pairs. Fixed used control, candidate, candidate, control. No Nsight, draw logging, route capture, external fan poll or restored state was used for these timings. The standard hardware and clock logs remained enabled in both arms. The [launcher and checks](../benchmarks/README.md#v209-independent-trials) verify the exact argument sequence, eleven file hashes and five live library paths. All 40 replies passed the frozen IDs, byte output, stops, task checks, verification counts, cache and memory checks. No start was discarded.

| Mean or pooled metric | Fixed control | Fixed both | Review control | Review both |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 8.859 | 8.869 | 7.370 | 7.476 |
| Tokenization, ms | 30.48 | 24.92 | 96.65 | 123.92 |
| Fresh prefill, s | 120.124 | 119.668 | 158.585 | 157.288 |
| Cold TTFT, s | 121.429 | 120.977 | 160.005 | 158.709 |
| Warm TTFT, ms | 10.51 | 10.56 | 1,677.08 | 1,676.34 |
| Process wall, s | 141.042 | 140.615 | 200.590 | 199.432 |
| Visible tok/s | 315.913 | 314.910 | 192.299 | 192.482 |
| Worst reply, tok/s | 299.891 | 297.090 | 181.372 | 181.349 |
| Follow-ups with waits, tok/s | — | — | 148.721 | 148.891 |
| Minimum free at reply boundaries, MiB | 707.34 | 707.34 | 831.34 | 827.90 |

Times use the [per-reply records](../benchmarks/v209-trials.csv). Cold TTFT uses the engine request timer. Process wall covers loading and all replies. Streaming pools visible intervals from first through last emission. Warm fixed replies reuse the fixed input after its first evaluation in that process. The review retains the prescribed prefix and evaluates each tool result. The [waits](../benchmarks/v209-waits.csv) include follow-up work before first emission.

| Workload and order | Control prefill, s | Candidate prefill, s | Seconds saved | Wall seconds saved | Candidate minus control mean SM MHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Review, candidate first | 158.687 | 155.096 | +3.591 | +3.155 | +32.37 |
| Fixed, control first | 120.334 | 119.630 | +0.704 | +0.593 | +3.83 |
| Fixed, candidate first | 119.913 | 119.705 | +0.208 | +0.263 | +0.71 |
| Review, control first | 158.483 | 159.480 | −0.996 | −0.839 | −14.53 |

Fixed prefill improved about 0.38% and full process time improved 0.30% on average. In both orders most of the saving occurred by [position 79,872](../benchmarks/v209-chunks.csv). Review prefill and wall time changed direction. Across 14 v147 control starts including these, sample standard deviations were 1.194 s fixed and 1.720 s review. These historical observations include different binaries and clock conditions. They describe variation, not a paired confidence interval.

The candidate missed both fixed generation gates. Ten of twelve replies cleared 300 tok/s, versus eleven for control. Both candidate misses were seed 17. Only prefill changed, so these measurements alone cannot attribute a generation slowdown to either new kernel. [Draft schedules](../benchmarks/v209-rounds.csv) stayed equal at 4.191 visible intervals per round on fixed and 1.857 on review, with 83.54% and 69.22% proposal acceptance. Review target verification alone averaged 20.59 s on the candidate, 5.56 s beyond the entire 15.04 s streaming budget at 300 tok/s. Sustained review speed needs a separate verification improvement.

[Hardware records](../benchmarks/v209-hardware.csv) show the same scheduled sweep payload on each arm, 36 copies totaling 17,515,413,504 bytes fixed and 45 totaling 21,894,266,880 bytes review. These counters cover a subset of the copies reported by Systems. First review turn expert and KV payloads remained 4,573,724,672 and 1,375,027,200 bytes. Available host RAM stayed above 62 GiB. Preserve v57 and v4-slim. Leave v147 as the development control and both new kernels opt-in. No release.

## Clock sensitivity

The [standard telemetry](../benchmarks/v209-clock-summary.csv) covers 1,082.291 s of trimmed prefill windows across eight starts. Four of 2,150 polls reported idle, 12 reported power limiting and 2,137 reported software thermal slowdown. Counters advanced 1,074.032 s for software thermal and 0.540 s for hardware thermal even though no individual prefill poll caught the hardware flag. Reasons can overlap. In the sampled first replies, 6 of 75 polls reported idle and 58 reported software thermal slowdown. These samples cannot resolve very short gaps. The dominant sustained prefill observation is thermal limiting. Fans were only measured separately in the diagnostic runs.

[Time-weighted means](../benchmarks/v209-power.csv) ranged from 1,272.55 to 1,315.49 MHz during prefill. The faster review candidate ran 32.37 MHz above its control. The slower one ran 14.53 MHz below. Elapsed time multiplied by mean clock differed by +0.203% and −0.507% in those two comparisons. This simple proxy depends on the workload. It cannot establish a causal correction.

[Check the assumption](../tools/clock209.py) by predicting the second identical v147 start within each historical series from the first. Compare using the first time directly with multiplying it by first MHz divided by second MHz. On six earlier pairs per workload, median absolute errors declined from 0.258 to 0.116 s fixed and 0.690 to 0.420 s review. The scaling helped five fixed and only three review pairs. On the two new controls, errors changed from 0.421 to 0.058 s fixed and 0.204 to 0.284 s review. Keep all wall measurements unadjusted.

If all elapsed prefill time scaled inversely with SM frequency, matching the goals at the candidate's observed work would require about 1,546 MHz fixed and 1,507 MHz review. These are sensitivity estimates. They neither establish achievable sustained frequencies nor prescribe clock settings. The current and default power limits were already the maximum 350 W, the highest sampled core temperature in the clean prefill windows was 78.53 °C and memory temperature was unavailable. No hardware settings changed.
