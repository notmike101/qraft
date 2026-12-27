# Four-chunk expert dispatch

[Qualification](PERFORMANCE_GOAL.md) · [Two-chunk implementation](EXPERT_WINDOWS.md) · [Previous timing controls](HOST_OVERLAP.md) · [Resource settings](../benchmarks/README.md#v69-four-chunk-expert-dispatch)

Four-chunk routing reduced fresh prefill in both orders on both primary workloads. It saved 6.41 seconds on the review and 1.84 seconds on the fixed prompt compared with the same executable running two chunks. The fixed throughput gate still failed. Keep the new switch experimental and v57 qualified.

## Why try larger groups?

In the [v68 review](../benchmarks/v68-shapes.csv), two families of routed products accounted for 53.61 seconds of GPU work. Each expert may have leftover positions after the full tiles. A short tile still loads the expert's weights. The [existing offline route counts](../benchmarks/v64-windows.csv) estimated 8.05 TB of logical gate and up reads with two chunks grouped together. Four chunks brought that estimate to 6.59 TB. The calculation assumes grouping on all layers including partial groups. It excludes cache effects, transfers and real scheduling restrictions. We tested whether the savings survived staging and a full request.

## Two independent tests

Both tests read Qraft's own packed model and compare against the kernel reading raw GGUF. They use synthetic FP32 inputs and eight distinct expert IDs per position from a previous full trace. The trace is local to the tests. Qraft computes its own routing at inference time. CUDA events include distribution of routes, both lists, input staging, all tails and both products. Each process covers eight layers and five prompt offsets, two seeds over two processes. The exact checks also cover uniform routing and routing every position to the same eight experts.

### Sharing coefficients inside one warp

A previous [eight-position coefficient test](DRAFT_SKIPS.md#prefill-experiment-with-shared-quantization-coefficients) was slower. [This test](../tests/warp_gate.cuh) uses the later four-position inputs and paired routes at a batch size of 512. Eight lanes read the same superblock header. Each lane handles one set of 32 values. Two shuffles distribute its FP32 slope and offset. Both products before subtraction are exact because the half multiplier and largest six-bit scale times five-bit code together require at most 22 significand bits. The new path keeps the original rounding at subtraction, accumulation order and reduction.

[All 9,600 timings](../benchmarks/v69-warp.csv) use one warm-up cycle followed by twelve measurement cycles with rotating order and direction. Each timing averages six repetitions. For each seed, layer, offset and direction we compared the median of six timings. The [complete results](../benchmarks/v69-summary.csv) retain the slower variants.

| Change | Q4_K median change in time | Q5_K median change in time |
| --- | ---: | ---: |
| 16 positions, six resource and conversion variants | −1.34% to +12.48% | −0.58% to +9.45% |
| Eight positions, eight rows per warp, arm 7 | −1.81% | −1.78% |
| Eight positions, four rows per warp, arm 8 | −0.97% | −0.48% |
| Four positions, arm 9 | −0.22% | −0.23% |

Arm 7 won 73 of 80 Q4_K comparisons and 80 of 80 Q5_K comparisons. In the [Nsight Compute samples](../benchmarks/v69-compute.csv) its two eight-position launches reduced executed warp instructions from 138.60 to 117.03 million for Q4_K and 125.42 to 101.74 million for Q5_K. The Q5_K arm also changed rows per warp and register budget. Retest this path at the new batch size before combining it with an engine candidate. It was disabled throughout the integrated tests.

### Four chunks versus two

The [window test](../tests/route_window.cu) processes 1,024 positions using two separate 512-position FFNs or one group of 1,024. It times only the gate and up parts of those FFNs. The first 512 processes exactly the same routes in each arm. The control restarts the list for the second half. Each result contains 8,388,608 floats including every selected expert on each position. All results and output guards matched. Both orders ran six times per input with six executions per measurement.

| Format | Two groups, median µs | One group, median µs | Median paired time change | Range across 80 comparisons |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 3,753.19 | 3,342.25 | −10.85% | −12.50% to −8.04% |
| Q5_K | 3,996.58 | 3,576.27 | −10.30% | −11.09% to −9.19% |

The larger batch was faster in all 960 matched pairs of [individual timings](../benchmarks/v69-group.csv). The two probes run at different times and can operate at different clocks. Only within-probe comparisons are paired.

The [separate down test](../tests/window_down.cu) checked all 301,989,888 output floats plus guards against raw Q5_K and signed Q6_K at 1,024 positions. Its [18 cases](../benchmarks/v69-down.csv) cover the maximum expert count, 1,120 long tiles with no short tiles, and 992 long tiles with 256 short tiles. Compute Sanitizer memcheck reported zero errors for each gate format at offset 132,352 and for the entire down test.

Nsight Compute profiled matching shapes on layer 0 and layer 25 from offset 132,352. The first two captures stopped after the controls because the original launch count covered only two lists. The published table keeps them as `group`. The repeated `complete` captures cover both 512-position lists and the 1,024-position list. One invocation of each arm produced the counters below. Profiling used kernel replay with clock control disabled.

| Format | DRAM reads before → after | Warp instructions before → after | Local load sectors before → after |
| --- | ---: | ---: | ---: |
| Q4_K | 995.75 → 665.73 MB | 1,282.47 → 1,137.97 M | 387,072 → 456,704 |
| Q5_K | 1,109.86 → 749.31 MB | 1,334.12 → 1,200.66 M | 0 → 0 |

The Q4_K path used more local loads even as integrated gate and up times fell. Device DRAM reads include routing, staging and input data. These counters do not measure PCIe traffic or the amount of work saved on a whole request.

## Integration and memory

The optional `--four-chunks` switch extends `--route-window` in the [standalone verifier](../tests/spec150.cu). Layers 0 and 1 still expand the token and PLE inputs in their original order. At each later layer, [the engine](../src/engine.cuh) evaluates the four 256-position attention or recurrent updates in sequence. Each update has its own residual, projection input and injection values. The FFN then routes 1,024 positions together, computes all eight experts per position and the shared expert, and scatters the results to their original positions. The same rank order applies to the weighted sums and the original injection kernel runs on each chunk. A sweep's last one to three chunks use the existing single-chunk graph. No group crosses a sweep. Tail input, decode, draft and rollback use the prior paths.

The [route lists](../src/grouped.cuh) allow 1,024 visits per expert. For every expert, the number of long tiles is the integer quotient of (visits + 3) divided by eight. A short remainder needs at most one more tile. With 8,192 assignments this gives at most 1,120 long tiles and at most 1,248 tiles of both types combined. The larger list and staging allocations live only while the attention partial buffer is free on the compute stream.

- The [staged input](../src/route_pair.cuh) uses at most 78 MiB in the attention partial buffer. After both projections finish, the down path reuses its space for the first part of a disjoint 64 MiB output and 19.5 MiB activation. Both fit before the routing list. The shared down product can reuse the up buffer after SwiGLU.
- The extra two residuals and four FFN inputs borrow 24 MiB from the local sweep storage. The planner deducts three planes before reserving future KV space. The first stage still covers 269 chunks. Reducing permanent capacity from 94 to 91 planes changes intermediate boundaries.
- The [independent schedule calculation](../tools/sweep69.py) checks those boundaries against the allocator's constraints. The fixed sweep lengths change from 269/198/118 to 269/195/121. The review changes from 269/248/171/63 to 269/245/170/67. The two paths consume the same 150,000 or 192,574 positions, including the final 240 or 318 positions outside these sweeps.
- No extra persistent device weights, pinned buffers or expert slots are needed. The 640 MiB free device floor, 16 GiB host reserve and pre-launch checks are unchanged. Free memory readings apply at the recorded checkpoints.

## What Nsight Systems measured

[One four-turn capture](../benchmarks/v69-sweeps.csv) with the candidate can be compared with the [earlier two-chunk trace](../benchmarks/v68-sweeps.csv). Each capture covers four layer sweeps, 192,256 positions out of 192,574. The small tail, setup, transition to decoding and replies are outside these ranges. Wall-clock tests below include them. The 61,623,680 expert IDs from the full opening match v68 in rank order, as do [the proposal records](../benchmarks/v69-checks.csv) and [per-turn checks](../benchmarks/v69-audit.csv). Every sweep group ran four long gate and up kernels and one long down kernel.

| Traced opening | v68 two chunks | v69 four chunks |
| --- | ---: | ---: |
| Elapsed within the four ranges | 173.402 s | 166.079 s |
| Union of kernel intervals | 171.782 s | 164.533 s |
| Sum of kernel durations | 171.825 s | 164.572 s |
| Grouped Q8 projections | 72.947 s | 71.712 s |
| Routed gate and up tiles | 27.237 s | 25.265 s |
| Expert matrix kernels including down and gate tails | 26.370 s | 23.123 s |
| Input staging for routed tiles | 0.926 s | 1.045 s |
| Activation for down | 0.461 s | 0.452 s |
| Attention tiles | 12.782 s | 12.600 s |
| Grouped recurrence | 6.183 s | 6.093 s |
| H2D reported by explicit copies | 29.636 GB | 29.636 GB |
| H2D overlapping kernels | 3.866 s | 3.872 s |
| H2D outside kernels | 0.740 s | 0.728 s |
| Device copies | 183.052 GB | 183.052 GB |

The two main routed families saved 5.22 seconds of summed kernel time. Staging cost an extra 119 ms. Most of the explicit host traffic already overlaps kernels. Overlap can still consume bandwidth and the explicit copy counter excludes mapped reads. Each [kernel family](../benchmarks/v69-shapes.csv) contributes summed time. Adding these numbers to the busy interval would count work twice. Profiles at different times also capture unrelated clock and workload variation. Use the paired unprofiled results for the size of a request gain.

### Grouped Q8 by projection

The two different input lengths at grid 4 × 16 × 128 share a short name. The [analysis](../tools/thermal69.py) reads each CUDA template signature and counts the live columns, including the 260-wide residual down output. [Per-sweep totals](../benchmarks/v69-products.csv) agree with the number of layers, active positions, elapsed kernel time and relaunch counts.

| Input → output | Uses per token | Trillion weight × activation terms | Summed GPU seconds |
| --- | ---: | ---: | ---: |
| 2,048 → 12,288 | 30 | 145.148 | 29.702 |
| 4,096 → 2,048 | 40 | 64.510 | 13.177 |
| 8,192 → 260 | 80 | 32.759 | 8.616 |
| 256 → 8,192 | 80 | 32.255 | 8.232 |
| 2,048 → 8,192 | 10 | 32.255 | 6.644 |
| 2,048 → 512 | 80 | 16.128 | 3.464 |
| 512 → 2,048 | 40 | 8.064 | 1.876 |

The [existing kernel](../src/zipped_prompt.cuh) multiplies each FP32 activation by the block scale and accumulates with the signed byte code. The rounded intermediate and lane reduction matter. A conventional dequantize-then-GEMM can change both. The largest projection alone accounts for 41% of this kernel family. Cutting its cost by 10% would be worth about three seconds before staging and scheduling costs. The residual paths take about a quarter longer per term and may benefit from different shapes.

## Why a higher acceptance count can cost time

The [profiled target](../benchmarks/v69-targets.csv) still verifies 944 singletons and 889 pairs in 2,429 rounds. Counting only [time with exactly one target kernel running](../benchmarks/v69-verification.csv) in these widths, joint gate and up took 0.979 s, narrow input took 0.918 s and tiled gate took 0.861 s. Overlapping kernels account for 0.735 s counted separately. The target alone takes about 20.6 s during the unprofiled review. All streaming work must fit in 15.04 s for 300 tok/s. Removing draft cost alone cannot meet this budget.

We [tested five alternative width rules offline](../tools/calibration69.py), with each detector reset at the start of each reply. The original audit supplies proposal rows at each possible anchor. The control reproduced the measured widths, rounds, skips and acceptance totals. For a low-yield prefix we tested three changes separately and in combination.

- **Observed yield** divides committed positions by the configured cost of previous rounds instead of using a fixed 250 tok/s marginal price.
- **Reliability** blends the current proposal score with earlier results from the same confidence quartile, first or later slot and relation between previewed draw and leader probability. The original prediction has weight 16.
- **Agreement** splits those observations again by agreement with the last overlapping draft when one exists. Each update includes only accepted positions and the first observed rejection. Neither the target result being predicted nor later feedback enters the choice.

Each [proposed schedule](../benchmarks/v69-calibration.csv) gets a [separate cost estimate](../benchmarks/v69-prices.csv) using measured time by width in the corresponding turn of both v68 overlap processes. The estimate restores a 1.25 ms charge per skipped draft to the observed width-one pool before crediting the new skips. Sensitivity checks vary that charge from 0 to 1.5 ms. The estimates cannot account for different correction, graph, placement or rollback costs within a width. No policy in this table changed live decoding.

| Review rule | Rounds | Accepted | Drafts skipped | Estimated change in ms | At 0 and 1.5 ms per skip |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing | 2,429 | 2,085 | 504 | 0 | 0 / 0 |
| Observed yield | 2,379 | 2,135 | 509 | +109 | +158 / +99 |
| Reliability | 2,473 | 2,041 | 510 | +102 | +87 / +105 |
| Agreement | 2,446 | 2,068 | 504 | −56 | −77 / −52 |
| Reliability and yield | 2,406 | 2,108 | 504 | +74 | +96 / +69 |
| Agreement and yield | 2,402 | 2,112 | 508 | +95 | +129 / +88 |

Observed yield accepted 50 more tokens but spent more on wide rounds. Agreement alone saved an estimated 30, −4, 23 and 8 ms in turn order, about 0.24% overall. At 150K all variants kept the 507 rounds and 1,624 accepted proposals. Estimated fixed differences were below 2 ms. These differences are too small to select a new live policy. The review delivers only 1.86 visible intervals per round against 4.19 on fixed. A change in proposal quality or narrow target cost needs a larger measured effect.

## Independent end-to-end runs

Both arms use the same executable, the v68 overlap configuration, one user, cold model state and the original prompt, tokenizer, histories, target sampler, random seeds, EOS rules and caps. The first pair in each workload ran in the opposite order to the second. The two-chunk arm is the same-build control. The v57 numbers are from the [qualification record](PERFORMANCE_GOAL.md). Measurements are means across two fresh launches or pooled interval rates. There is no timing subtraction for preparation.

| Metric | v57 | Two chunks | Four chunks | Target |
| --- | ---: | ---: | ---: | ---: |
| Fresh 150K prefill, s | 155.853 | 133.613 | 131.773 | ≤100 |
| Fresh review prefill, s | 209.550 | 179.214 | 172.802 | ≤135 |
| Review generation, tok/s | 186.734 | 191.510 | 191.777 | ≥300 |
| Follow-ups including waits, tok/s | 143.763 | 147.845 | 148.251 | ≥200 |
| Fixed generation, tok/s | 316.322 | 314.464 | 313.024 | ≥316 |
| Slowest fixed reply, tok/s | 300.950 | 298.255 | 297.611 | ≥300 |

The [individual process starts](../benchmarks/v69-attempts.csv) and [every turn](../benchmarks/v69-trials.csv) include all timings. Setup includes model loading and opening tokenization. TTFT starts at the native request after setup. For a first turn this includes fresh prefill, transition and first output. Process time includes setup and exit.

| Process in order | Model s | Setup s | Tokenize ms | Prefill s | TTFT s | Process s | Pooled tok/s | Worst turn | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Review four A | 6.232 | 7.717 | 98.218 | 169.553 | 171.001 | 211.967 | 191.845 | 181.337 | 148.279 |
| Review two A | 6.131 | 7.667 | 98.537 | 177.994 | 179.432 | 220.136 | 191.903 | 181.213 | 148.279 |
| 150K two A | 6.355 | 9.274 | 23.600 | 132.386 | 133.707 | 154.868 | 315.075 | 299.902 | — |
| 150K four A | 6.292 | 9.126 | 27.442 | 131.439 | 132.762 | 152.775 | 314.123 | 298.928 | — |
| 150K four B | 6.363 | 9.299 | 24.627 | 132.106 | 133.431 | 153.917 | 311.933 | 297.611 | — |
| 150K two B | 6.265 | 9.361 | 25.369 | 134.840 | 136.162 | 156.145 | 313.855 | 298.255 | — |
| Review two B | 6.336 | 7.883 | 95.801 | 180.435 | 181.869 | 222.983 | 191.118 | 181.014 | 147.413 |
| Review four B | 6.065 | 7.581 | 97.800 | 176.051 | 177.479 | 218.266 | 191.709 | 181.288 | 148.223 |

The review saved 8.44 and 4.38 seconds of prefill. Full wall time fell by 8.17 and 4.72 seconds. The first candidate started at a higher median clock than the last one, 1,350 versus 1,290 MHz over the prefill window. The range of the gains matters. At 150K, prefill fell by 0.95 and 2.73 seconds, and full wall time fell by 2.09 and 2.23 seconds. Both orders improved on both workloads. Gains are smaller at 150K and the sample is too small to predict a precise saving.

Both builds reproduced target IDs, rendered bytes, cached lengths, tool inputs, seeds, stopping points and [width counts](../benchmarks/v69-rounds.csv). Across twelve candidate fixed replies the median was 309.44 tok/s and the range was 297.61–369.74. Three missed 300, compared with two on the control. Across eight candidate review replies the median was 193.41 and the range was 181.29–204.67. Follow-up TTFT had a median of 1.734 s and a maximum of 1.758 s. The slowest 64-interval window was 120.72 tok/s on review and 220.57 on fixed.

Each review had 2,085 acceptances out of 3,012 proposals, 504 draft skips and 615 rollbacks. Each fixed process recorded 1,624 out of 1,944, no skips and 160 rollbacks. There were no fallbacks. Per review the expert bank served 8,972 misses with 18.774 GB of fills. KV fetched 445,474 pages with 3.649 GB. Each fixed process required 825 expert fills and 63,140 KV pages. The two schedules requested identical bytes. No predictive fetches or persistent extra slots were introduced.

### Clock limits and headroom

The [clock samples](../benchmarks/v69-clocks.csv) followed [the same window definition](DEVICE_CLOCKS.md) in every process. Of 2,392 prefill samples, all were in P2, three reported idle and 2,376 reported software thermal slowdown. Over 1,206.45 seconds of sampled windows, software thermal counters advanced 1,195.88 seconds, hardware thermal 0.48 s, software power capping 1,200.20 s and power braking 0 s. These periods can overlap. Median GPU activity was 100%, median SM clock was 1,320 MHz and memory stayed at 9,701 MHz.

The first three columns below are medians across eight processes of [each ten-second window](../benchmarks/v69-thermal.csv). The final three come from [a separate trace](../benchmarks/v69-periods.csv) of the four-chunk review. They describe the same grid sizes in three windows. For routed work, the distribution of experts and weights varies even for identical grids.

| Period | SM MHz | Core °C | Watts | 2,048 → 12,288 µs | Grouped recurrence µs | Gate tile 32 × 1,120 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | 1,380 | 76.99 | 306.06 | 1,205.35 | 247.22 | 1,244.28 |
| Middle | 1,327.5 | 77.73 | 292.82 | 1,331.62 | 273.49 | 1,319.46 |
| Late | 1,297.5 | 77.91 | 294.04 | 1,345.73 | 276.16 | 1,322.44 |

The large projection took 11.6% longer late than early. Independent processes and different instrument overhead preclude attributing a per-kernel delay to a specific sensor. An idle-prevention loop is particularly unattractive while the device already reports thermal and power limits. We kept the driver and cooling settings intact.

The [hardware records](../benchmarks/v69-hardware.csv) show a PCIe Gen 3 ×8 link and about 0.23–0.25 CPU cores in use during candidate prefill. The host does most of its work during setup and at sweep boundaries. Available physical RAM never fell below 65 GiB in those candidate samples. Device checks after replies reached 768 MiB on the review and 652 MiB on fixed, 16 and 12 MiB below the respective control readings. Only 12 MiB remain above the 640 MiB floor on the tightest case. Checkpoint readings cannot rule out shorter allocation peaks. Do not increase permanent storage on this path.

### An independent wheel mirror incident

We fixed the implementation, options and agent history rules before opening [79 local files](../benchmarks/v70-incident-files.csv) from pip 26.1.2. This is a staged incident in a separate two-file adapter. The pip code is real. It supplies the behavior to trace. A local tool adapter checks a request for candidate rows, validates the syntax of two proposed edits and compares three sets of expected artifacts. Those sets exercise equivalent names, numeric ordering, post releases, pre-releases, yanked files, exact pins, missing versions and a resync with ties. Five tool replies depend on model answers. The last response gets a term check and manual review. This test has no role in scheduling decisions.

[Each six-turn replay](../benchmarks/v70-incident.csv) began with 195,806 occupied tokens and an 8,192-position reserve. Each reply could generate up to 768 tokens. The model started from empty state in all six runs. Timings include the read, tokenization and evaluation of the new tool result on each follow-up.

The [independent comparison](PAIRED_LOADS.md#independent-six-turn-comparison) isolates the two-chunk schedule, four-chunk schedule and the new Q8 read order using one build. See the full report for latency, output checks and task failures.

## Decision

Retain four chunks as an opt-in prefill experiment. Primary workloads showed lower prefill, first-token and process times in both orders. Review generation changed by only 0.27 tok/s against the control and fixed generation regressed by 1.44 tok/s. The 100 s and 135 s prefill budgets, both agent speed targets, and the pooled and per-reply fixed requirements all remain open. Keep v57 and v4-slim available. The three near-capacity comparisons are still required before any promotion. The next priorities are [large Q8 projections, sustained clock behavior and useful tokens per target round](OPTIMIZATION_ROADMAP.md).
