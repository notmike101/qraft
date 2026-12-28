# More reuse in the expert gate

## Why test 32 routes?

The [v82 route count study](../benchmarks/v82-reuse.csv) found that a 32-route kernel could cover about 79% of assignments in the six-chunk windows. Each warp can then reuse the same decoded weights for twice as many routes as [v82](COMPACT_DOWN.md). The test was whether that saves enough time to pay for a larger register footprint, rearranging the lists and launching another grid. The decision metric is full wall time on a fresh prompt and a coding session.

## Schedule and numerical contract

[Schedule](../src/quad_gate.cuh) · [Product](../src/routed_tiles.cuh) · [Engine](../src/engine.cuh)

Each window has 1,536 positions and 12,288 assignments. The existing list groups consecutive tiles of up to eight routes by expert. A warp constructs a prefix for groups of four regular tiles. At an offset divisible by 32 this requires at least 29 assignments left for that expert. The compact list stores **both original pair indices** for every such group. At most one pair per expert remains for the width-16 grid. The original width-eight and short grids cover the rest. The maximum width-32 grid has 408 groups, allowing three padding positions per expert. The extra count fits in the existing rounded allocation.

The wider warp evaluates two gate and two up rows. Each half writes a separate 16-route activation panel using the original reduction tree, column order and destination. The down projection consumes the two ordinary pair indices, then scatters every contribution to its original token and rank. The option requires compact down. It has no effect on the first two layers, partial windows, incremental processing or speculation. No expert is removed or approximated.

## v83 stage measurements

[All measurements](../benchmarks/v83-strip.csv) · [Paired medians](../benchmarks/v83-summary.csv) · [Instructions](../benchmarks/v83-instructions.csv) · [Counters](../benchmarks/v83-compute.csv)

The [probe](../tests/group_span.cu) uses eight layers and five positions in the frozen review, with recorded expert IDs and synthetic activations. Each event averages three executions of a 3,072-position strip including list construction, input staging, gate, up, activation and down through ranked scatter. Ten passes alternate direction. Compare medians of five within each layer, start, process and order. These comparisons share hardware and input data within a process.

Each arm matched all 50,331,648 FP32 output words per strip and preserved the surrounding fences. Six additional distributions cover concentrated and uniform traffic and the maximum capacities of the short, single, paired and four-tile lists. The [offline check](../tools/quad83.py) reconstructs the partition at every count from 0 to 1,536. The 19 control kernels matched v82 by instruction hash. Compute Sanitizer memcheck reported zero errors on layers 2 and 25.

| Gate / down | Reorder only | Gate, 4 rows | Gate, 2 rows | Down, 4 rows | Down, 2 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K / Q5_K | −0.32% | −6.90% | +9.33% | −1.99% | +5.98% |
| Q4_K / Q6_K | −0.23% | −6.05% | +7.19% | −0.08% | +1.60% |
| Q5_K / Q6_K | −0.001% | −6.60% | +2.19% | +0.19% | +1.63% |

Negative changes mean lower median elapsed time relative to arm 0, the v82 schedule. **Arm 2** won all 80 comparisons on seed 83. It was selected before checking seed 84, which confirmed all 80. The individual reductions ranged from 2.14% to 11.01%. Retain the four-row down variant as a possible Q5_K-only follow-up. It won 33/40 there but only 53/120 on Q6_K. Keep all down variants in the probe for now.

### Why occupancy fell

Nsight Compute captured all 140 launches per format at offset 130,816. The main grid grew from 168 to 255 registers per thread, dropping achieved occupancy from about 24.7% to 16.5%. The following sums cover the two windows of gate products and input staging. They exclude list construction and down.

| Gate | Time, ms | Warp instructions, millions | GPU DRAM reads, MB | Main grid long scoreboard stalls |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 8.364 → 7.640 | 3,282 → 2,872 | 1,399 → 1,486 | 28.63% → 19.71% |
| Q5_K | 8.826 → 7.949 | 3,493 → 2,988 | 1,575 → 1,746 | 26.14% → 20.28% |

The faster path issued fewer instructions despite higher measured DRAM traffic. Neither selected gate recorded local loads. The two-row Q4_K alternative incurred 32.6 million local load sectors. Both two-row gates needed substantially more global load sectors. These are GPU counters under replay. Use the sweep trace to measure host traffic and independent processes for wall time.

## Why the first integration stopped

[First pair](../benchmarks/v84-trials.csv) · [v84 guard events](../benchmarks/v84-failures.csv) · [v85 profiler guard](../benchmarks/v85-failures.csv)

The initial v84 Systems capture recorded the full 61,623,680-byte route array, identical to v82. The verifier then stopped at the first end-of-reply guard with 567.89 MiB free. In two unprofiled reviews both arms finished at 750.15 MiB free. The gate reduced prefill from 165.376 to 160.603 s and full wall time from 207.502 to 202.732 s. The fixed control with the wider gate **disabled** failed at verification graph setup with 622.15 MiB free. No further starts were made in that series. The cause of the difference in free memory from the prior day is unresolved.

### v85 memory placement

Use `--lean-reserve` in both arms. The fixed test saves one complete branch point to page-locked host memory and restores it for the other five replies. Each transfer includes the original recurrent state and logits, 67,174,400 bytes per copy. The agent never branches from this checkpoint. Its live recurrent state and rollback journal remain on the device. The new mode skips the unused agent checkpoint. Both modes retain the original planner reservation so the saving goes toward free memory.

The draft arena now budgets the vocabulary IDs and seven logit rows by actual vocabulary size, trimming 15.1875 MiB at 26,624 entries. Both cases still have 5,683,456 unused bytes at the end. The allocator checks each request and no tensor or history was shortened. All 493 [CUDA instruction hashes](../benchmarks/v85-instructions.csv) match [v84](../benchmarks/v84-instructions.csv). All 488 prior entries match v82 and the five additions match the stage probe.

The first v85 node trace finished three turns, then hit the 640 MiB guard at the fourth end-of-reply check with 611.32 MiB free. Preceding checks ranged from 647.89 to 764.95 MiB. The route digest again matched. All profiler runs stay outside the independent process averages.

## Nsight Systems on the opening

[Control sweep timings](../benchmarks/v85-control-sweeps.csv) · [Control timeline](../benchmarks/v85-control-timeline.csv) · [Candidate sweeps](../benchmarks/v85-sweeps.csv) · [Candidate timeline](../benchmarks/v85-timeline.csv) · [Grid samples](../benchmarks/v85-periods.csv) · [Verification](../benchmarks/v85-verification.csv)

Both traces below used the same v85 executable, memory setting, CUDA graph node tracing and 50 ms flush interval. The candidate completed the entire conversation. Its [route and draw hashes](../benchmarks/v85-checks.csv) matched v82 byte for byte. The control finished the same prefill, including the full [route audit](../benchmarks/v85-control-checks.csv), then [stopped at 615.45 MiB](../benchmarks/v85-control-failures.csv) during generation. Only its three completed sweeps enter the comparison. The flush setting did not reliably eliminate profiler memory pressure. No generation claim relies on the failed trace.

| Time across 751 full chunks, seconds | Control | Wider gate |
| --- | ---: | ---: |
| Six-chunk gate, schedule and staging | 25.365 | 23.392 |
| Six-chunk down | 16.732 | 16.865 |
| All routed products, lists and staging including smaller batches | 45.116 | 43.317 |
| Q8 projections | 71.900 | 72.377 |
| Host uploads outside kernels | 1.007 | 1.007 |
| Union of all kernels | 160.166 | 158.986 |
| Whole sweep span | 162.016 | 160.818 |

Kernel families use time with no competing kernel. Simultaneous copies may still be present. The rows overlap. The gate's summed kernel time was 25.367 vs 23.394 s. Exclusive gate time fell in each sweep, by 0.822, 0.759 and 0.391 s. The new regular width-32 grid's early, middle and late medians were 3.140, 3.252 and 3.220 ms. It handles fewer routes than the old regular grid. Its residual grid and list costs are included in the gate total.

Both openings moved 22.338 GB host to device and 183.052 GB device to device in the sweeps. Of 3.471 s of candidate uploads, 2.465 s overlapped kernels. These figures exclude model load, prompt tail and the transition to generation. The same-binary trace saved 1.199 s of total sweep time. Comparing v85 directly against the older v82 trace instead gives a 0.750 s regression, including a 1.462 s increase in summed Q8 time. The profiler settings and clocks can differ. Use the independent starts below to decide whether the change is worth retaining.

## v85 independent pairs

[Trials](../benchmarks/v85-trials.csv) · [Timeline of starts](../benchmarks/v85-attempts.csv) · [Memory settings](../benchmarks/v85-anchors.csv) · [Hardware](../benchmarks/v85-hardware.csv) · [Clock sampling](../benchmarks/v85-clock-summary.csv) · [Energy estimates](../benchmarks/v85-power.csv) · [Rerun instructions](../benchmarks/README.md#v83-through-v85-wider-expert-gates)

Every row started from an empty process on the RTX 3090. Both arms used v82's compact down, three sweeps, eight workers, the new memory setting and identical target sampling. Folding stayed off. Only the wider gate changed. The first and last pairs replayed the same four-turn coding review in opposite orders. Between them came two fixed pairs in opposite orders. Each fixed process evaluated the entire 150,000-token input before generating six replies from the branch point.

The model column measures the target loader. Load includes initialization up to the verifier's fresh prompt diagnostic. The tokenization column is in milliseconds. Request TTFT starts after initialization. Wall time covers the entire process, including all replies. The phases overlap and should not be added.

| Process | Model s | Load s | Tokenize ms | Prefill s | TTFT s | Wall s | Pooled tok/s | Minimum tok/s | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent85-cache-quad85 | 6.243 | 7.708 | 97.038 | 160.723 | 162.151 | 202.997 | 192.486 | 181.86 | 148.871 |
| agent82-cache-keep85 | 6.173 | 7.640 | 101.026 | 164.747 | 166.169 | 207.076 | 192.765 | 181.87 | 148.956 |
| v85-keep85 | 6.249 | 9.106 | 25.886 | 124.870 | 126.180 | 146.161 | 316.608 | 300.11 | — |
| v85-quad85 | 6.206 | 9.075 | 25.564 | 122.698 | 124.013 | 143.813 | 316.681 | 299.53 | — |
| v85-quad85b | 6.282 | 9.098 | 27.831 | 122.746 | 124.063 | 143.945 | 316.329 | 299.69 | — |
| v85-keep85b | 6.048 | 8.909 | 25.169 | 125.101 | 126.416 | 145.946 | 315.893 | 301.57 | — |
| agent82-cache-keep85b | 5.899 | 7.359 | 97.009 | 164.673 | 166.095 | 206.655 | 192.554 | 181.68 | 148.746 |
| agent85-cache-quad85b | 6.016 | 7.532 | 100.162 | 162.071 | 163.499 | 204.479 | 192.617 | 181.47 | 149.116 |

- **Fixed.** Prefill fell from 124.9855 to 122.7224 s. Mean TTFT fell from 126.298 to 124.038 s. Process time fell from 146.054 to 143.879 s. The two wall savings were 2.348 and 2.002 s.
- **Review.** Prefill fell from 164.710 to 161.397 s. Mean TTFT fell from 166.132 to 162.825 s. The four turns took 203.738 s against 206.865 s. The two wall savings were 4.079 and 2.175 s.
- **Limits.** All four faster starts had higher observed mean SM clocks, by 0.42% to 1.48%. Integrated clock samples and estimated board energy fell in all four pairs. Software thermal slowdown was reported in 2,189 of 2,207 prefill samples. Each run reported 100% median GPU utilization and PCIe Gen3 ×8 under prefill load. The largest sampled receive rate was 11,516,357 KiB/s. Two starts per arm are insufficient to isolate the clock effect.
- **Headroom.** All eight processes cleared the 640 MiB check with minimum boundary readings of 704.15 MiB fixed and 830.15 MiB agent. Sampled available host RAM stayed above 67 GiB. Fixed checkpoint saves averaged 10.39 ms and restores 10.43 ms, about 403 MB total per process across both directions. Median candidate warm fixed TTFT rose to 10.52 ms from less than 1 ms with the old device checkpoint. Agent turns incurred no checkpoint transfers.

### Streaming and decision

All 40 replies matched reference target IDs, rendered output, stop conditions and recorded task outcomes. This does not establish new task success. The review advanced from 192,574 to 199,194 tokens with 4,515 visible tokens. The 2,429 verification rounds, 2,085 accepted proposals out of 3,012, 615 rollbacks, 8,972 expert misses and 445,474 KV misses held constant. Requested expert and KV bytes were 18.774 and 3.649 GB per review.

Fixed streaming pooled 316.505 tok/s against 316.250 for control. The candidate's median was 314.255 and its maximum was 375.122. Seed 17 fell below 300 on both starts at 299.528 and 299.692. The control minimum was 300.109. The worst candidate 64-interval window reached 221.38 tok/s. Median per-reply p50 and p95 gaps were 0.003 and 17.351 ms, reflecting bursts of accepted tokens.

Review streaming pooled 192.551 against 192.659 tok/s. Candidate replies ranged from 181.471 to 206.054 with a median of 194.653. The slowest 64-interval window ran at 121.48 tok/s. Median per-reply p50 and p95 gaps were 6.282 and 14.066 ms. Follow-ups including first-token waits reached 148.993 against 148.851 tok/s. Their median and worst candidate TTFT were 1.737 and 1.748 s. Target verification alone averaged 20.570 s, already above the 15.037 s total streaming budget. Drafting cost 2.710 s, sampling 72 ms and rollback 12 ms.

**Keep v85 as an experimental prefill control.** It saved full process time in both orders on both workloads. The slowest fixed replies and the combined prefill and agent targets still fail. Keep v57 qualified and v4-slim available. Reserve the near-capacity conversations and unseen coding work for an eligible build.
