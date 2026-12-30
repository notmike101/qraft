# Starting temperature and shared weight conversion during prefill

[Reproduction](../benchmarks/README.md#v210-idle-intervals-and-v211-shared-q8-decoding) · [Prior matched runs](PAIRED_STAGE.md#independent-requests) · [Q8 loop samples](Q8_LOOP.md#v202-instruction-samples)

## v210 fresh review protocol

The [v209 starts](../benchmarks/v209-power.csv) showed a 43 MHz difference between the two candidate reviews. A longer idle period could reduce the initial temperature and let the GPU sustain higher clocks. To make this useful for serving, a benefit would have to last beyond the first layer sweep and offset any imposed delay. No improvement from waiting counts toward the fresh prefill goal.

Use the same v209 binary on the unmodified v147 path for all four starts. Each fresh process evaluates the full 192,574-token opening with all 74 files and continues through the three tool responses at seeds 16–19. Only the requested idle period changes. Use 90, 0, 0 and 90 extra seconds in that order. The first process follows an already idle GPU after prior checks. The other three follow a full review and validation. Sample immediately before the launcher and every five seconds during explicit waits. Include actual polling time in the delay. The sum of process and deliberate idle time excludes orchestration and offline verification.

Estimate per-sweep device conditions from the [ordinary clock log](../benchmarks/v210-clocks.csv). Use model load time plus logged cumulative prefill durations to approximate boundaries. Omit two seconds at the beginning and one at the end of each sweep to limit transition errors. Use trapezoidal time averages and subtract clock-event counters at the first and last included polls. Report elapsed time for every token, including the 318 after the three complete layer sweeps. Counters and instantaneous event flags measure different things and can overlap. These are process-relative estimates. They do not align CPU samples to individual GPU launches.

### Results and decision

| Start | Added wait, s | Start °C / fan % | First sweep, s | Middle, s | Last, s | Prefill, s | TTFT, s | Process, s | Process + wait, s | Visible / follow-up tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 90.064 | 63.78 / 39 | 62.876 | 59.410 | 32.718 | 157.432 | 158.857 | 199.803 | 289.867 | 192.571 / 149.066 |
| B | 0.063 | 64.12 / 85 | 62.287 | 60.323 | 32.927 | 157.961 | 159.383 | 200.167 | 200.229 | 192.430 / 148.509 |
| C | 0.063 | 63.94 / 85 | 62.462 | 59.728 | 32.944 | 157.566 | 158.983 | 199.438 | 199.501 | 192.424 / 148.758 |
| D | 90.066 | 60.75 / 46 | 61.830 | 59.537 | 33.156 | 156.945 | 158.362 | 199.005 | 289.072 | 192.135 / 148.612 |

[Waits](../benchmarks/v210-idle.csv) · [All replies](../benchmarks/v210-trials.csv) · [Timing boundaries](../benchmarks/v210-chunks.csv) · [Hardware](../benchmarks/v210-hardware.csv) · [Sweep intervals](../benchmarks/v210-sweeps.csv) · [All attempts](../benchmarks/v210-attempts.csv)

The long waits preceded prefill reductions of 0.529 and 0.621 s. Counting the delay, wall time grew 89.638 and 89.571 s. Start A warmed slightly during the idle interval and its first sweep took 0.589 s longer than B. D began 3.19 °C cooler than C, with an early mean SM clock of 1,323 versus 1,302 MHz. D saved 0.632 s in the first sweep but lost 0.212 s in the last, running at 1,269 versus 1,278 MHz. The two pairs have different initial conditions. There is no evidence here for a sustained benefit from a wait, and no test of a changed fan or power policy.

Across [1,222 trimmed prefill polls](../benchmarks/v210-clock-summary.csv), 1,210 reported software thermal slowdown, four reported idle and one reported hardware thermal slowdown. Software thermal counters advanced 608.18 s, hardware thermal 0.30 s and power 611.06 s over 615.66 s of coverage. The power flag appeared in only twelve polls. Keep counters and flags separate and avoid inferring an individual limiting sensor. Mean power in the measured sweeps varied from 292.7 to 298.2 W. All four reviews passed the v147 checks, including frozen prompts, generated IDs, rendered bytes, EOS, target schedule and memory floors. Minimum free VRAM at boundaries was 827.90 MiB. No hardware settings changed. Reject deliberate cooldown.

## v211 sharing expanded weights across four warps

The original 128-thread block has four warps processing different output rows at the same 16 positions. The [new replay kernel](../tests/team_q8.cuh) gives all four warps the same four rows and assigns each a separate 16-position group. Each warp decodes one of four consecutive 128-feature weight groups and publishes it to all warps in the block. The math still multiplies FP32 activation by the original scale before accumulating with the signed code, in exactly the same order. No global conversion pass, wider persistent weights or additional PCIe transfers are required.

Use the [v202 Nsight Compute samples](../benchmarks/v202-sites.csv) to count only code and scale conversions and their corresponding global loads. Match both sampling intervals to [the v209 launch counts and durations](../benchmarks/v209-products.csv). For each vector of four codes or scales, the model saves three of four decodes across warps. Charge a 128-bit shared store by the producer, a 128-bit shared load per warp and one or two barriers per loop. Leave byte extraction costs unchanged. This equal-instruction estimate omits latency, bank effects, changed indexing, unused lanes and changes in instruction scheduling.

| Arm | Shared data | Shared buffers | Projected DeltaNet saving | Projected saving, all three products |
| --- | --- | ---: | ---: | ---: |
| 0 | Original path | 0 | Reference | Reference |
| 1 | Codes | 1 | 0.468 s | 0.784 s |
| 2 | Codes and scales | 1 | 0.961 s | 1.609 s |
| 3 | Codes and scales | 2 | 0.973 s | 1.630 s |

A single buffer needs a second barrier before overwrite. Two buffers alternate, letting the publication barrier fence the previous read before the corresponding buffer is reused. Scale stores have one writer per warp. Reject candidates that lose on the complete projection including staging, in either order, before considering integration.

### Results and decision

Two unprofiled processes replayed the nine frozen panels in opposite traversal orders. Each pass used all four arms in balanced order, 24 passes per panel, twelve repeated projections per event and 1,728 events overall. Inputs were packed identically before timing. Compare paired medians for each panel and process, then take the median of these 18 changes. Positive time changes are slower. Retain every timing. An initial forward command used a slash path unsupported by the command shell and failed before the executable started. Its error log remains separate.

| Arm | Median time change | Control first / test first | Faster cases | Median issue activity | Median long scoreboard |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Reference | — | — | 81.27% | 6.24% |
| 1 | +119.32% | +120.18% / +118.21% | 0/18 | 35.47% | 67.69% |
| 2 | +113.11% | +111.47% / +112.72% | 0/18 | 37.07% | 67.20% |
| 3 | +99.62% | +99.51% / +97.95% | 0/18 | 39.71% | 65.04% |

[Events](../benchmarks/v211-events.csv) · [Order splits](../benchmarks/v211-summary.csv) · [Compute metrics](../benchmarks/v211-compute.csv) · [Weighting](../benchmarks/v211-weighted.csv) · [Fingerprints](../benchmarks/v211-instructions.csv) · [Sanitizers](../benchmarks/v211-safety.csv)

Each arm matched all 17,301,504 reference words and output fences, with zero memcheck errors. Racecheck and synccheck covered one full CTA for both input lengths and all three candidates. The codes-only build specialization reports an unused shared scale array at compile time. It does no scale staging. No local load or store sectors were recorded.

In the first DeltaNet sample, double buffering reduced executed instructions from 479.72 to 464.58 million and global load sectors from 217.06 to 205.26 million. L2 reads rose from 63.96 to 148.25 million sectors while DRAM read bytes fell from 39.18 to 30.33 million. Long scoreboard waits were far more common than barrier waits in samples where the scheduler issued nothing. The [v209 weighted estimate](../benchmarks/v211-weighted.csv) for arm 3 changed from a projected 1.63 s saving to a 49.49–49.80 s regression. The instruction model misses latency and memory locality. Reject all three. These timings have no direct request-level interpretation.

## v212 isolating block layout

[Direct packed kernels](../tests/locality_q8.cuh) test whether separating the four warps across different input positions alone causes the regression. All arms use the original conversions, `zipProducts` and XOR reduction without shared buffers or barriers. Arm 1 preserves v211's one warp per 16-position input group. Arms 2 and 3 put six or twelve warps on the same input group, compared with four in the control. The last two use 96 output rows per stripe with a warp-uniform return for padding. The [v75 experiment](SIX_CHUNKS.md#v75-q8-launch-geometry) changed block size to 64 or 256 threads. Here all arms target twelve resident warps per SM, subject to register allocation. Use the same balanced replay and panel checks as v211.

| Arm | Input sharing | Median change | Control first / test first | Faster cases | Median issue activity | Median long scoreboard |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Four warps | Reference | — | — | 81.28% | 6.12% |
| 1 | One warp | +98.13% | +95.51% / +98.63% | 0/18 | 39.65% | 74.42% |
| 2 | Six warps | +3.43% | +2.97% / +4.77% | 2/18 | 80.29% | 4.11% |
| 3 | Twelve warps | +5.30% | +4.96% / +7.25% | 0/18 | 79.92% | 3.55% |

[Events](../benchmarks/v212-events.csv) · [Order splits](../benchmarks/v212-summary.csv) · [Compute metrics](../benchmarks/v212-compute.csv) · [Weighting](../benchmarks/v212-weighted.csv) · [Fingerprints](../benchmarks/v212-instructions.csv)

Each variant again matched 17,301,504 words plus fences. Memcheck reported zero errors. The four kernels used 167 registers per thread and no local memory traffic was recorded. Across the three DeltaNet panels the median global load count stayed at 217.06 million sectors. Median L2 reads were 63.63, 153.26, 48.07 and 30.30 million sectors respectively. In arm 1, the layout alone reproduces almost the entire v211 double-buffered slowdown. That change alters both the block's inputs and how rows map onto the grid. This comparison cannot separate their contributions. Arms 2 and 3 reduce L2 reads and long waits but lose time on both traversal orders. Arm 2 alone projects a 2.29 and 1.00 s regression on the three v209 products.

**Decision.** Keep four warps reading the same 16 input positions. Do not integrate either replay into the engine. Revisit weight sharing only with a schedule that preserves input locality, useful issue rate and resident warps. These two screens yield no new production speed measurement. The four fresh v210 controls run the existing engine unchanged.

## v213 pricing two-dimensional warp groups

Can a block keep the input reuse of v212 while spreading the conversion cost across several 16-position groups? [The model](../tools/budget213.py) fixes four output rows per warp and admits at least four warps per input group and two groups per weight tile. At 168 registers per thread, twelve warps consume 64,512 registers out of 65,536. Two rectangular shapes preserve twelve resident warps under this register constraint. This calculation does not establish that either variant would compile at that register count or fit the available shared memory.

| Warps per input group | Groups | Buffers | Shared bytes per block | Equal issue saving | With v212 issue rates |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 3 | 1 | 33,792 | 1.199 s | 1.199 s |
| 4 | 3 | 2 | 67,584 | 1.218 s | 1.218 s |
| 6 | 2 | 1 | 50,688 | 0.618 s | 0.055 s |
| 6 | 2 | 2 | 101,376 | 0.639 s | 0.076 s |

[All 36 estimates](../benchmarks/v213-layouts.csv) use the same nine panels and 50.108 summed GPU seconds in v209. For codes and scales individually, charge five original instructions per vector, one shared load per consumer and one store per producer. Include one or two barriers per 512 features. Leave shifts unchanged. Charge the original kernel time for the last 16 positions of the three-group layout and incomplete 24-row tiles of the two-group layout. The last column scales the remaining instructions by the ratio of control to observed issue activity for the corresponding v212 input layout. Neither estimate prices extra address arithmetic, uneven producer work, barrier stalls or separate tail launches.

**Decision.** Defer both layouts. Even the largest equal-issue estimate falls below the 1.720 s sample standard deviation of 14 prior control prefills. That comparison guides experiment priority. It supplies neither a confidence interval nor a hard speed limit. No new CUDA launch, end-to-end gain or change to the qualified configuration follows from this calculation.
