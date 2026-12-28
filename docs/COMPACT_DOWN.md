# Reuse the expert schedule for down projections

## Why revisit pairing?

The [v64 paired down screen](PAIRED_ROUTES.md) lost every comparison on one prompt chunk. The gate now works on [six chunks together](SIX_CHUNKS.md). For 1,536 positions there are 12,288 expert assignments, averaging 48 per expert. The old 256-position batch averaged eight. The fused gate already constructs compact lists for paired and unpaired tiles and puts four consecutive activation vectors in memory for a pair. The [v78 sweep trace](../benchmarks/v78-shapes.csv) spent 18.24 summed seconds in the regular six-chunk down grids alone.

The hypothesis was that a warp can reuse the dequantized down weights across 16 routes cheaply enough to pay for extra registers and the additional launch. It must reduce elapsed time for the complete routed stage including packing, list construction and scatter. A subsequent full-request test determines the engineering decision.

## Implementation

[Projection dispatch](../src/compact_down.cuh) · [Accumulation](../src/grouped.cuh) · [Probe](../tests/group_span.cu)

The gate compacts its regular tiles once. For a pair beginning at an expert offset divisible by 16 there are at least 13 routes left. The two original regular tiles hold up to 16 routes. When only five through twelve remain at such an offset the regular tile covers at most eight. Any last one through four positions are on the existing tail list. The new down dispatch uses the same schedule index and reads the original tile number for both the activation address and the scatter destination. It preserves guards on the original list, expert offset, remaining count and output index.

- Each pair warp computes four adjacent output channels for up to 16 routes, retaining the same ordered FP32 operations, signed Q6_K codes, Q5_K scales, minima and lane reduction.
- Singles retain the eight-route width. Short tiles still use the original four-route kernel and the delayed tail storage offset.
- Every selected expert writes its contribution to the original token and rank. The subsequent weighted reduction, shared expert, attention and recurrent state are unchanged.
- Only six-chunk prompt windows use the option. The first two layers, leftover chunks, partial prompt tail, verification and decode retain their original dispatch. Reuse the existing schedule in the attention workspace. No new device allocation, host copy, route prediction or context restriction is involved.

## v81 routed stage screen

[Measurements](../benchmarks/v81-strip.csv) · [Pairwise medians](../benchmarks/v81-summary.csv) · [Nsight Compute](../benchmarks/v81-compute.csv) · [Machine code](../benchmarks/v81-instructions.csv)

Each sample processes two adjacent 1,536-position windows. The harness replays the actual route IDs for eight layers at five positions in the 192,574-token review with deterministic synthetic activations. It constructs lists, stages inputs, evaluates gate and up, activates, reads the down weights and scatters outputs. A timing sample averages three executions after warm-up. Ten passes alternate forward and reverse order. Compare medians of five passes per layer, start, seed and order. These are correlated measurements within each process.

Before timing, check all 50,331,648 FP32 output words per strip and every fence. Five additional constructed distributions cover concentrated experts, uniform traffic and the exact maximum numbers of short, single and paired tiles. Each layout matched the reference on all ten distributions for all eight layers and both seeds. The 15 existing six-chunk GPU kernels matched v78 by instruction hash.

| Gate / down formats | Arm 1, four rows and three blocks | Arm 2, four rows and four blocks | Arm 3, two rows and four blocks |
| --- | ---: | ---: | ---: |
| Q4_K / Q5_K | −7.20% (40/40) | −6.43% (40/40) | −0.72% (27/40) |
| Q4_K / Q6_K | −4.78% (40/40) | −5.43% (39/40) | −0.22% (24/40) |
| Q5_K / Q6_K | −4.20% (79/80) | −5.10% (78/80) | −0.38% (50/80) |

Rows are output channels per warp and blocks are the minimum resident blocks in the launch bounds. Negative changes mean faster. Arm 1 won all 80 comparisons on seed 81 and was selected before analyzing seed 82. It won 79 of the next 80. The one loss cost 0.336%. Arm 2 merits a separate Q6_K test if that grid remains a material cost.

### What changed inside the down projection

Nsight Compute profiled all 86 kernel launches per format combination at prompt offset 130,816, across four arms. The table sums only down kernels from both windows, including singles and tails, for the control and selected variant.

| Down type | Product time, ms | Warp instructions, millions | DRAM reads, MB | L2 read sectors, millions |
| --- | ---: | ---: | ---: | ---: |
| Q5_K | 5.377 → 4.571 | 2,312 → 1,848 | 569 → 688 | 177.6 → 169.4 |
| Q6_K | 6.632 → 5.864 | 3,031 → 2,539 | 657 → 787 | 219.0 → 182.3 |

Fewer instructions came with higher measured GPU DRAM reads. Those reads are distinct from host PCIe transfers. The Q5_K single grid also recorded 233,472 local load sectors across two windows. Both selected paired grids had zero local load sectors. The unprofiled stage timings include the cost of the singles. Counter replay times alone do not establish a request improvement.

## v82 full review trace

[Expert assignments](../benchmarks/v82-reuse.csv) · [Disjoint timeline](../benchmarks/v82-timeline.csv) · [Sweeps](../benchmarks/v82-sweeps.csv) · [Verification rounds](../benchmarks/v82-targets.csv) · [Audit](../benchmarks/v82-audit.csv)

The [offline replay](../tools/reuse82.py) groups the same 58,368,000 recorded expert assignments from the eligible windows two ways. With 256 positions, 36,569,058 assignments fit paired tiles (62.65%). With 1,536 positions, 53,150,054 do (91.06%). The 4,750 live windows offer 3,342,509 pairs and 525,962 regular singles. The same windows contained 7,210,980 regular tiles before pairing. This explains why the old result was worth revisiting. Counts come from frozen routes for analysis only. The running engine derives its lists from live router decisions.

The [instruction audit](../benchmarks/v82-instructions.csv) matched all 484 existing CUDA entry points against v78 and all four selected additions against v81. Compute Sanitizer memcheck reported zero errors on the integrated probe for layers 2 and 25, including all three alternatives and the control. The Systems trace reproduced all 61,623,680 selected expert IDs, the full sampling audit and the verifier schedule of [v76](../benchmarks/v76-checks.csv).

| Three prompt sweeps, seconds | Archived v76 | v82 |
| --- | ---: | ---: |
| Exclusive six-chunk down | 19.412 | 16.527 |
| Exclusive six-chunk gate, activation and staging | 25.234 | 25.114 |
| All routed work including lists and single chunks | 47.641 | 44.618 |
| Exclusive Q8 products | 71.851 | 70.915 |
| H2D copies outside kernel intervals | 1.005 | 1.004 |
| Sweep wall time | 164.265 | 160.067 |

The routed subtotal includes the first two lines. The time in six-chunk down fell by 2.885 s, or 14.9%, despite an extra grid per window. Explicit host-to-device copies held at 22.338 GB and device-to-device copies at 183.052 GB. The separate captures also differed in Q8 scheduling and clocks. Use the unprofiled, same-executable trials below for a request comparison.

## Independent starts

[Order](../benchmarks/v82-attempts.csv) · [Every reply](../benchmarks/v82-trials.csv) · [Hardware](../benchmarks/v82-hardware.csv) · [Clock windows](../benchmarks/v82-power.csv) · [Replay instructions](../benchmarks/README.md#v81-and-v82-compact-down)

Only `--compact-down` changes. Both arms use the three-sweep review schedule and leave the v78 Q8 folding switch off. Each row starts a new process and evaluates the entire first input from empty state. Load includes the model work, shown separately in the data. TTFT is request time. Process wall time includes startup, all replies, tool continuations or prefix hits and shutdown. Generation counts first-to-last visible intervals. Follow-ups include all first-token waits.

| Workload in run order | Compact | Load s | Tokenize ms | Prefill s | Cold TTFT s | Process s | Visible tok/s | Follow-up tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Review | On | 7.355 | 94.627 | 162.706 | 164.137 | 204.632 | 193.120 | 149.502 |
| Review | Off | 7.335 | 101.633 | 167.230 | 168.654 | 209.349 | 192.569 | 149.049 |
| Fixed | Off | 8.922 | 24.496 | 127.260 | 128.571 | 148.354 | 315.624 | — |
| Fixed | On | 9.220 | 24.659 | 124.747 | 126.060 | 146.042 | 316.143 | — |
| Fixed | On | 9.173 | 25.213 | 124.915 | 126.226 | 146.140 | 316.351 | — |
| Fixed | Off | 9.219 | 24.972 | 126.749 | 128.062 | 147.914 | 316.142 | — |
| Review | Off | 7.334 | 97.636 | 167.477 | 168.898 | 209.572 | 192.582 | 148.946 |
| Review | On | 7.478 | 95.545 | 165.503 | 166.924 | 207.672 | 192.177 | 148.768 |

### What repeated

- Fixed prefill saved 2.514 and 1.835 s, averaging 124.831 s against 127.005 s. Mean TTFT fell from 128.316 to 126.143 s. Mean process time fell from 148.134 to 146.091 s.
- Review prefill saved 4.524 and 1.973 s, averaging 164.105 s against 167.353 s. Mean TTFT fell from 168.776 to 165.530 s. Mean wall time for the four-turn session fell from 209.461 to 206.152 s.
- The candidate's mean SM clocks were 1.60% higher in the first review pair and 0.50% lower in the second. Fixed clocks rose 0.57% and 0.17%. Integrated clock samples and estimated board energy during the measured windows were lower in all four comparisons. Software thermal slowdown appeared in 2,229 of 2,243 prefill polls. GPU utilization averaged over 99.7% during each sampled window. The magnitude of the timing gain remains uncertain with two starts per arm.
- All eight starts used PCIe Gen3 ×8 under prefill load. Sampled peak RX reached 11,103,515 KiB/s. Free CUDA memory at reply boundaries reached a low of 659.969 MiB fixed and 787.969 MiB on the review in both arms. That leaves under 20 MiB above the 640 MiB fixed guard. Preserve admission checks. Available system RAM stayed above 67 GiB during sampled prefill.

### Generation and decision

All 40 replies matched reference IDs, rendered bytes, stops and recorded task results. Fixed pooled speed moved from 315.883 to 316.247 tok/s. The slowest control was 299.386. All twelve candidate replies exceeded 300, with a minimum of 300.044, median of 313.885 and maximum of 373.771. The slowest candidate 64-interval window reached 222.890 tok/s.

The review generated 4,515 visible tokens in 2,429 rounds, with 2,085 of 3,012 proposals accepted and 615 rollbacks in every run. Expert and KV requests held at 18.774 and 3.649 GB. Review speed pooled 192.647 against 192.575 tok/s, and follow-ups reached 149.134 against 148.998. Median and worst candidate follow-up TTFT were 1.725 and 1.746 s. The slowest candidate review reply streamed at 181.616 tok/s and its slowest 64-interval window reached 121.594 tok/s. The small differences in generation changed sign between orders.

**Retain compact down as an experimental prefill improvement.** It reduced full process time in both orders on both workloads. Its measured generation margin is small and the prefill and agent targets remain open. Continue testing from this engineering control. Keep v57 qualified and v4-slim available. Independent near-capacity sessions and unseen coding tasks remain reserved for qualification. Matching the existing answers preserves their known errors.
