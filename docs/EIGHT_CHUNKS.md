# Eight chunks of routed work per expert window

[Reproduction](../benchmarks/README.md#v145-and-v146-larger-expert-windows) · [Earlier six-chunk design](SIX_CHUNKS.md) · [Route replay](../tools/window145.py) · [CUDA probe](../src/eight_window.cuh)

## v145 capacity and route screen

[Basalt PR 5280](https://github.com/jesdga95/basalt/pull/5280) revisited discrete-GPU prompt slice sizes for recurrence and residual mixing. We tested the broader batching idea on a different part of Qraft. Group eight 256-position chunks at the expert stage while keeping recurrence and attention in order. Reuse the existing 32-, 16-, eight- and four-route gate arithmetic. Pair 16 routes for down as before. Count all routed assignments, including cold ones and short tails. This design uses Qraft's kernels and measurements throughout.

### Proposed scratch layout

The original [six-chunk allocation](../src/engine.cuh) leaves only 425,472 bytes in the borrowed attention partials. Increasing the window requires separate storage for activations and a longer input panel. For a capacity of 2,048 assignments per expert, at most 2,144 regular tiles are needed. Each expert has at most one short tail. The panel alone takes 134 MiB, exceeding the 133.03125 MiB of partials.

| Proposed reuse after the last attention update | Required | Capacity |
| --- | ---: | ---: |
| Contiguous partials and scores for the panel, groups, schedule and router data | 138.166 MiB | 169.777 MiB fixed, 182.094 MiB review |
| Dead normalized vector through expert coefficients for activated values | 35.500 MiB | 38.199 MiB |
| First part of up and activation buffers for token records | 4.508 MiB | 5 MiB |
| Remaining activation space for mixer coefficients | 2.031 MiB | 3 MiB |

The [capacity check](../tools/window145.py) includes 256-byte alignment. Six extra residual planes and the eight FFN inputs require 64 MiB, taking 20 MiB more from the existing sweep pool. That leaves 146 MiB. Keep the 22-plane parked input reserve, future KV loan boundaries and the original sweep guard. These are byte and scheduling checks only. Production integration would still need live range checks for every borrower, graph capture and KV boundary tests.

| Opening | Current sweep chunks | Proposed sweep chunks | Windows per eligible layer | Singleton chunks |
| --- | --- | --- | --- | ---: |
| 150,000 | 312 / 213 / 60 | 312 / 211 / 62 | 72 × 8 plus 1 × 6 | 3 |
| 192,574 | 312 / 288 / 151 | 312 / 286 / 153 | 93 × 8 plus 1 × 6 | 1 |

The six-chunk remainder matters. Without it, the longer dispatch would create six additional singletons on each workload. Layers 0 and 1, partial prompt tails and the shared expert remain outside this estimate.

### Predicted cost

Replay the actual [v143 route fingerprint](../benchmarks/v143-checks.csv) over the same 192,000 positions per layer from layer 2 through 39. That covers 58,368,000 routed assignments. Reconcile all 114 original layer and sweep combinations against [v118](../benchmarks/v118-tail.csv). Count the new tiles across the shifted sweep boundaries. For each layer and grid separately, scale v143's measured duration by the ratio of live tile counts. Retain the measured [4,750 six-chunk intervals](../benchmarks/v145-stages.csv) and [both tile schedules](../benchmarks/v145-groups.csv).

| Product | Six-chunk tiles | Proposed tiles | Measured s | Model s | Model savings s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate 32 | 1,450,231 | 1,529,033 | 15.501 | 16.345 | −0.843 |
| Gate 16 | 442,047 | 354,885 | 2.826 | 2.268 | +0.558 |
| Gate 8 | 525,962 | 407,465 | 2.200 | 1.704 | +0.496 |
| Gate 4 | 600,437 | 451,851 | 1.867 | 1.405 | +0.462 |
| Down 16 | 3,342,509 | 3,412,951 | 14.341 | 14.644 | −0.303 |
| Down 8 | 525,962 | 407,465 | 1.531 | 1.185 | +0.346 |
| Down 4 | 600,437 | 451,851 | 1.155 | 0.869 | +0.286 |

The model suggests 1.001 s less summed kernel time. It does not account for inactive blocks, differing grid sizes, clocks, overlap, list construction or changed sweep boundaries. Test equivalent complete strips before considering engine integration.

## v146 equal-work CUDA test

The [strip harness](../tests/group_span.cu) evaluates 6,144 positions per observation, four six-chunk windows against three eight-chunk windows. Every repetition clears counts, distributes all eight assignments per position, schedules tails and regular tiles, stages inputs, computes the fused gate and up projections and scatters all down outputs to their original ranks. CUDA events cover the entire strip. Results exclude the router, shared expert, other layers and final weighted sum. Activations are seeded synthetic FP32 inputs. Weights come from the checkpoint and route IDs from five real review spans in eight layers. Both arms see the same values.


### Validation

The [rebuilt engine](../benchmarks/v146-engine.csv) retained all 524 v142 instruction fingerprints. The probe includes 517 kernels. All [498 common symbols](../benchmarks/v146-strip-isa.csv) match the engine instructions, including the 37 six-chunk specializations. Only the schedule construction helper and index lookup needed generalizing in [quad_gate.cuh](../src/quad_gate.cuh). There is no eight-chunk engine switch in this build.

Each seed checked 88 layer and route combinations, including concentrated, uniform and maximal tail, single, pair and quad schedules. Each comparison checked all 100,663,296 FP32 words of the ranked down output bit for bit and checked guards. The separate Q4_K / Q5_K and Q5_K / Q6_K memcheck runs reported zero errors. The harness uses an isolated arena. Its guards cannot detect a production buffer still in use by an earlier or later layer.

### Measurements

Run seeds 146 and 147 in independent processes. For each layer and real route span, alternate arm order for ten passes with three full strips per CUDA event. Reverse the starting order between seeds. Use the paired change of the two medians within each case. Negative changes mean faster execution. The two order columns each use five observations per arm per case. CPU disassembly of the binaries ran during part of both processes. No other GPU workload or profiler ran during the timing intervals.

| Gate / down weights | Faster | Median | Range | Six first / eight first |
| --- | ---: | ---: | ---: | ---: |
| Q4_K / Q5_K | 20/20 | −2.96% | −5.61% to −0.65% | −2.71% / −2.99% |
| Q4_K / Q6_K | 20/20 | −2.68% | −3.76% to −1.82% | −2.62% / −2.80% |
| Q5_K / Q6_K | 40/40 | −2.96% | −4.53% to −1.42% | −2.77% / −3.02% |
| All | 80/80 | **−2.82%** | −5.61% to −0.65% | −2.72% / −3.00% |

The separate seed medians were −2.89% and −2.82%. Splitting by order, eight chunks won 78/80 comparisons when six ran first and 80/80 when eight ran first. Retain both losses. [Raw observations](../benchmarks/v146-strip.csv) · [All paired medians](../benchmarks/v146-summary.csv)

### Nsight Compute

[168 profiled launches](../benchmarks/v146-compute.csv) cover the same token span starting at position 130,816 in layers 2 and 25. The original path issues four sets of 12 kernels, the new path three. Counters below sum each complete set of kernels. The isolated profile uses different clocks and replay conditions from the unprofiled events.

| Gate / down | Six → eight summed ms | Warp instructions | DRAM read GB | Global load sectors | Local load / store sectors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K / Q5_K | 24.651 → 24.090 | −2.82% | 4.472 → 3.869 | +0.28% | 480,256 each → 388,096 each |
| Q5_K / Q6_K | 27.810 → 27.081 | −2.86% | 5.242 → 4.355 | −0.60% | Zero in both |

The smaller DRAM counts are compatible with more effective reuse. Global load sectors changed little. The Q5_K down projection's eight-route residual grid accounted for the observed local traffic. The profiles do not measure PCIe savings.

### Decision

Advance eight chunks to an **opt-in integration test**. At the observed v143 routed interval of 40.681 s, a proportional 2.82% reduction would be about 1.15 s before other costs. No end-to-end time credit is assigned. The control stays at six chunks. Verify the alias lifetimes, final-stage KV writes, shared expert dispatch, target outputs, real graph replay and memory headroom before running the paired fixed and review comparisons. Preserve the six-chunk fallback for any remainder or unsupported layout.

## v147 integration

[Reproduction](../benchmarks/README.md#v147-mixed-expert-windows) · [Verifier](../tests/spec150.cu) · [Kernel dispatch](../src/eight_window.cuh) · [Storage model](../tools/sweep147.py) · [Trace checks](../tools/session147.py)

The verifier now accepts `--eight-chunks` on top of the v131 command line. It requires the drained six-chunk path, quad gate and compact down. Triple gate and the alternate Q6 dispatches are incompatible. No default changed. Attention, recurrence, expert choice and rank order stay the same. The switch changes how many independent routed positions can share expert weight loads.

The 134 MiB panel alone exceeds the 133.03 MiB partial buffer. After attention, the panel, lists and router fields occupy 144,877,056 contiguous bytes across partials and scores. The separate 35.5 MiB activation fits in 38.20 MiB of expired normalization and projection scratch. The mixer starts 1 MiB into the activation field used for token storage. The engine checks adjacency and bounds. A layout with insufficient panel space retains the smaller path. The larger reservation leaves 83 permanent sweep slots, down from 85. A six-chunk window covers a remainder of six or seven before switching to single chunks.

### Integrated checks

All [524 prior kernel fingerprints and 19 additions](../benchmarks/v147-instructions.csv) matched v146. Both isolated format checks passed Compute Sanitizer with seed 147. The full review ran under Nsight Systems with graph node tracing. It retired 43 prefill graphs. Its [route and draw hashes](../benchmarks/v147-checks.csv) matched [v131](../benchmarks/v131-checks.csv). The audit checked 61,623,680 route choices, all 4,515 visible IDs, rendered bytes, stopping points and [2,429 verification rounds](../benchmarks/v147-targets.csv). The [four turns](../benchmarks/v147-profile-turns.csv) had 2,085 accepted proposals out of 3,012, 615 rollbacks and no fallback. The lowest reported free VRAM at a reply boundary was 780.76 MiB. These checks cover the review path. The separate unprofiled runs below cover fixed. Near-capacity inference remains open.

### Profile results

Each trace covers the same 751 full chunks, or 192,256 positions. The final 318 prompt positions and generation are outside these sweep totals. The second boundary moved from 153,600 to 153,088. Comparing individual late sweeps would charge different amounts of work. The v131 trace comes from an earlier process. CPU disassembly ran during part of the new capture.

| Measure | v131 | v147 |
| --- | ---: | ---: |
| Full expert windows across layers | 4,750 × six | 3,534 × eight and 38 × six |
| Single chunks across layers | 1,540 | 1,540 |
| CUDA kernel calls in sweeps | 654,881 | 626,609 |
| Sweep wall time | 150.499 s | 148.525 s |
| Exclusive routing including singles | 43.072 s | 41.741 s |
| Exclusive Q8 | 71.845 s | 71.339 s |
| H2D during sweeps | 22,337,993,728 bytes | 22,337,993,728 bytes |
| H2D outside kernels | 1.006 s | 1.014 s |
| Device copies | 46,698 | 46,295 |
| Device copy payload | 185,266,340,864 bytes | 185,266,340,864 bytes |

[Control windows](../benchmarks/v147-control.csv) and [candidate windows](../benchmarks/v147-stages.csv) each cover 12 launches per full window. Total time from list creation through ranked scatter fell from 40.090 to 38.836 s. The 32-route gate and 16-route down kernels together grew by 0.896 summed seconds. Smaller gate and down grids more than offset that increase. The [exclusive partition](../benchmarks/v147-timeline.csv) also includes singles and separates concurrent kernels. Copy time overlaps kernels. The [sweep totals](../benchmarks/v147-sweeps.csv) include all H2D, including inputs beyond the 21,894,266,880 bytes logged for 45 weight copies.

The trace supports testing the switch in complete requests. It provides no evidence of PCIe relief. Unchanged Q8 code also ran faster, so the full 1.973 s sweep difference cannot be attributed to routing. The unprofiled comparison below measures request time directly.

### Matched requests

Eight independent unprofiled starts used the same executable. Each fixed process opened with 150,000 tokens and produced six replies. Each four-turn review started with 192,574 tokens across 74 files and finished at 199,194 occupied. Cold TTFT uses the request timer. Whole process includes model loading and teardown. Streaming pools first-to-last visible intervals. Follow-up rates include waits for the three tool responses.

| Metric | Fixed control | Fixed v147 | Review control | Review v147 |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 8.940 | 9.034 | 7.521 | 7.502 |
| Tokenization, ms | 24.556 | 27.400 | 95.831 | 94.415 |
| Fresh prefill, s | 117.927 | 116.866 | 155.214 | 153.765 |
| Cold TTFT, s | 119.242 | 118.180 | 156.641 | 155.203 |
| Warm TTFT mean, ms | 10.590 | 10.534 | 1,666.377 | 1,666.627 |
| Warm TTFT worst, ms | 11.107 | 10.628 | 1,747.199 | 1,750.336 |
| Whole process, s | 138.971 | 137.897 | 197.124 | 195.833 |
| Pooled visible tok/s | 316.591 | 317.326 | 193.322 | 193.660 |
| Slowest reply, tok/s | 300.805 | 300.906 | 182.302 | 182.378 |
| Follow-ups with waits, tok/s | — | — | 149.590 | 149.741 |
| Minimum reported free MiB | 753.332 | 707.332 | 877.332 | 831.332 |

Positive savings favor the candidate. Clocks and energy cover the observed prefill polling window. They are sensitive to start order and thermal conditions.

| Pair in execution order | Prefill control → test, s | Saved prefill / TTFT / process, s | Mean SM MHz | Board kJ |
| --- | ---: | ---: | ---: | ---: |
| Review, candidate first | 154.599 → 152.120 | +2.479 / +2.459 / +2.459 | 1,340 → 1,353 | 45.40 → 44.89 |
| Fixed, control first | 118.267 → 116.889 | +1.378 / +1.384 / +1.476 | 1,323 → 1,333 | 34.19 → 33.89 |
| Fixed, candidate first | 117.587 → 116.842 | +0.745 / +0.740 / +0.672 | 1,332 → 1,333 | 34.15 → 33.99 |
| Review, control first | 155.829 → 155.410 | +0.419 / +0.416 / +0.122 | 1,325 → 1,320 | 45.53 → 45.26 |

[Every request](../benchmarks/v147-trials.csv) · [Process records](../benchmarks/v147-attempts.csv) · [Thermal samples](../benchmarks/v147-clocks.csv) · [Power windows](../benchmarks/v147-power.csv) · [Verification widths](../benchmarks/v147-rounds.csv)

### Where the time went

The [equal-position comparison](../tools/sweep108.py) combines the last two sweeps because their boundary moves by 512 tokens. Up to 79,872 tokens the two fixed pairs saved 0.778 and 0.530 s. From there through 149,760 they saved 0.600 and 0.217 s. In review order the first interval saved 0.210 s then lost 0.040 s. From there through 192,256 it saved 2.274 and 0.463 s. The partial tails and remaining prefill work changed by less than 6 ms in every pair. [Raw positions](../benchmarks/v147-chunks.csv)

The [layer analysis](../tools/window_cost147.py) connects the profile to [real routing counts](../benchmarks/v145-groups.csv). Both arms cover 58,368,000 assignments in full windows. Width-32 gate tiles rose from 1,450,231 to 1,529,033. Four-route tails fell from 600,437 to 451,851. Across the seven gate and down grids, holding cost per live tile constant within each layer predicts 0.986 summed seconds saved. The profiles recorded 1.263 s. Neither quantity can be added to the request gains.

The [clock samples](../benchmarks/v147-clock-summary.csv) reported software thermal slowdown at 2,088 of 2,105 prefill polls. None reported hardware slowdown or power brake at the poll. Mean GPU utilization was 99.69–99.88%. In the reverse review the candidate ran 5.16 MHz slower and still finished sooner. Multiplying elapsed prefill time by mean SM frequency as a sensitivity check gave decreases of 0.42–0.66% across the four pairs. This calculation assumes all work scales inversely with frequency. Only the elapsed measurements count. Board energy covers the sampled prefill interval only. With just two starts per arm, the 0.122 s reverse review process saving is particularly uncertain.

### Correctness and costs

The 40 replies across all starts matched the reference IDs, bytes, seeds, stops and task checks. Each six-reply fixed start had 2,131 visible tokens, 507 rounds, 1,624 accepted of 1,944 proposals and 160 rollbacks. The review repeated the profiled counts in both arms. Effective visible intervals per round were 4.191 fixed and 1.857 review. Mean review target verification was 20.501 s for six chunks and 20.462 s for eight. Warm review TTFT rose 0.25 ms on average and 3.14 ms at worst. The observed generation differences are too small to claim a decode improvement.

[Hardware](../benchmarks/v147-hardware.csv) and [graph records](../benchmarks/v147-settings.csv) show the cost of another window size. Graphs retired rose from 23 to 33 on fixed and 30 to 43 on review. Minimum free VRAM at reply boundaries fell 46 MiB on each task. The fixed margin above the 640 MiB guard was 67.33 MiB. Peak sampled device use was 23,521 MiB. Available physical RAM stayed above 65 GiB. PCIe ran at Gen3 ×8. Each review requested the same 18,773,786,624 expert and 3,649,323,008 KV bytes across generation. These counters measure requested bytes separately from sampled PCIe rates.

### Development decision

Use **v147 eight chunks as the next opt-in prefill control**. It improved prefill, cold TTFT and process time in all four comparisons and cleared the fixed throughput gates. Seed 17 was the slowest fixed reply at 300.906 tok/s. Keep v131 as the smaller fallback for comparisons and v57 as the qualified reference. The previous v143 combination had lower absolute prefill means in a separate session and missed the fixed minimum. No same-session comparison ranks v143 against v147.

The new [planner checks](../tests/verify.cpp) cover the 83-plane budget at all layer splits and historical transfer-task capacities through 262,144 positions. They cannot show actual VRAM headroom or output correctness at those sizes. Require fresh transfer and unseen coding tests before promotion. Continue at the [working objective](PERFORMANCE_GOAL.md#resume-here).

## v151 testing a wider Q6_K down projection

[CUDA probe](../tests/quad_down.cuh) · [Reproduction](../benchmarks/README.md#v151-through-v153-routed-product-experiments) · [Unprofiled events](../benchmarks/v151-strip.csv) · [Pair medians](../benchmarks/v151-summary.csv) · [Nsight Compute](../benchmarks/v151-compute.csv)

### Hypothesis and controls

The [six-chunk experiment](QUAD_ROUTES.md) had already found losses for two output rows and mixed results for four. In v147, the gate grouped 89.35% of eligible Q6_K down pairs into quads. The [route check](../tools/route147.py) counted 954,891 quads and 227,683 residual pairs across 2,232 eight-chunk windows. Their width-16 down kernels took 9.867 summed seconds in the review. Does higher coverage pay for a separate residual dispatch?

Use the gate schedule without rebuilding it. Consume the first of each two consecutive pair indices once at width 32. Compare two output rows to keep 64 accumulators per lane and four rows to avoid doubling activation loads. Both alternatives use the original 16-route arithmetic for residual pairs, then the unchanged single and short kernels. All 517 shared [instruction fingerprints](../benchmarks/v151-instructions.csv) matched the v147 engine.

Each process checked six layers with Q4_K or Q5_K gates, five frozen review offsets and six constructed distributions. The checks included all 100,663,296 ranked FP32 words per 6,144-position strip and boundary fences. Inputs were synthetic, with actual weights and recorded routes on the five timed cases. The CPU list check covers occupancies from zero through 2,048. Compute Sanitizer reported zero errors at offset 130,816 on layers 16 and 25.

Each timing covers three strips per event including grouping, staging, both gate products, activation, down and scatter. Across twelve passes per case the three layouts took every permutation twice. Use per-case medians and keep both seeds and orders. Positive changes mean slower execution.

| 32-route down | Faster | Median change | Seed 151 / 152 | Control / candidate first | Min to max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two rows | 0/60 | +2.988% | +3.029 / +2.934% | +3.202 / +2.703% | +2.347 to +10.123% |
| Four rows | 5/60 | +0.975% | +0.950 / +0.984% | +1.013 / +0.946% | −0.528 to +8.237% |

### Why fewer instructions lost

Nsight Compute captured 228 launches. The first four numeric columns below sum the down grids, including the residuals, over three windows. Registers are per thread. Occupancy and issue activity are medians for the main down grid. Global load sectors measure requests at the load unit. Physical DRAM bytes include the effect of caching.

| Layer and layout | Down ms | Warp instructions, billions | Global load sectors, billions | DRAM read GB | Registers | Occupancy | Issue active |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 control | 11.497 | 4.982 | 1.768 | 1.362 | 166 | 24.07% | 75.32% |
| 16 two rows | 12.714 | 4.741 | 3.070 | 1.368 | 168 | 24.33% | 62.11% |
| 16 four rows | 11.803 | 4.599 | 1.718 | 1.372 | 254 | 16.41% | 63.91% |
| 25 control | 11.525 | 4.987 | 1.768 | 1.401 | 166 | 24.07% | 75.35% |
| 25 two rows | 12.737 | 4.748 | 3.059 | 1.430 | 168 | 24.33% | 62.17% |
| 25 four rows | 11.804 | 4.607 | 1.718 | 1.403 | 254 | 16.42% | 64.02% |

The two-row kernel raised global load sectors by 73–74%. Long scoreboard stalls rose from about 12.4% to 31.3–31.4% in the main grid. Four rows reduced instructions further while driving occupancy down. Neither case showed local loads or stores. Reduced weight decoding failed to outweigh the costs in either configuration.

**Decision.** Reject both layouts for integration. Keep width 16 with four output rows. These are routed strip results only. The [next study](TEN_CHUNKS.md) varies the grouping window while keeping that kernel.
