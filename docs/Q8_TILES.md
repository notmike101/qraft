# Grouped prompt projections and single-position verification

[Goal and qualification](PERFORMANCE_GOAL.md) · [Previous draft study](DRAFT_SKIPS.md) · [Reproduction](../benchmarks/README.md#v63-grouped-q8-projections)

**Grouping more Q8 inputs shortened fresh prefill in both run orders. The single-position kernels did not deliver a repeatable improvement in agent speed.** The four-turn review opened 3.44 seconds sooner on average. Streaming averaged 192.18 tok/s versus 192.31 in the control. Both switches remain experimental and off by default. Keep v57 as the qualified reference and v4-slim as the earlier fallback.

## Results from fresh processes

One RTX 3090 processed every input token from empty state. The comparison used the [same binary](https://github.com/notmike101/qraft/commit/1e0e3c5edbbfc0e62baa9f827e0d80c05de46d65) in both arms. We ran the review candidate then control, two fixed pairs in opposite orders, then the review control and candidate. No profiling ran during these trials. The [process timeline](../benchmarks/v63-attempts.csv) includes the [incomplete first fixed control](../benchmarks/v63-exclusions.csv) described below. Only complete sessions enter the paired rates.

| Workload | v57 reference | Same-build control | Both switches | Goal |
| --- | ---: | ---: | ---: | ---: |
| Fresh 150,000-token prompt | 155.853 s | 146.291 s | 145.344 s | ≤100 s |
| Fresh 192,574-token opening | 209.550 s | 195.670 s | 192.235 s | ≤135 s |
| Four-turn streaming | 186.734 | 192.310 | 192.184 | ≥300 tok/s |
| Follow-ups including first-token waits | 143.763 | 148.792 | 148.673 | ≥200 tok/s |
| Fixed streaming | 316.322 | 313.776 | 313.649 | ≥316 tok/s |
| Slowest fixed reply | 300.95 | 298.878 | 295.074 | ≥300 tok/s |

The two prefill reductions against the matched control were **0.65% at 150K** and **1.76% on the review**. The larger reductions of 6.74% and 8.26% against [v57](PACKED_ACTIVATIONS.md) span multiple revisions. The first review pair streamed 0.45 tok/s faster with the switches. The reverse pair streamed 0.70 tok/s slower. With two pairs and opposite directions, the data do not establish a streaming gain.

The [request table](../benchmarks/v63-trials.csv) records the model timer, full setup, tokenization, prefill, request to first token, last token and process wall time. Some timers overlap. TTFT starts at the request, after setup. Wall time includes setup, all turns and exit. Pool streaming by dividing total first-to-last intervals by total streaming seconds. For follow-ups divide 2,979 visible tokens by total time from request start to last token across three turns, including [tool feedback and first-token waits](../benchmarks/v63-waits.csv).

| Review in run order | Prefill s | TTFT s | Wall s | Pooled tok/s | Slowest turn | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Candidate A | 189.317 | 190.752 | 231.479 | 192.933 | 182.017 | 149.375 |
| Control A | 194.610 | 196.038 | 236.627 | 192.483 | 181.596 | 149.033 |
| Control B | 196.731 | 198.154 | 238.604 | 192.139 | 181.433 | 148.553 |
| Candidate B | 195.152 | 196.590 | 237.204 | 191.441 | 181.038 | 147.978 |

The 74-file review grew from 192,574 to 199,194 occupied tokens. Each process produced 4,515 visible tokens. Candidate model loading averaged 6.004 s within 7.625 s of setup. Tokenization averaged 118.6 ms. Mean TTFT fell from 197.096 to 193.671 s. Mean full session time fell from 237.615 to 234.342 s. Including setup and all input work, the two candidate processes produced 19.50 and 19.03 visible tok/s.

| Review turn | Visible | Stop | Candidate mean TTFT s | Control tok/s | Candidate tok/s | Accepted / proposed |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1,536 | Cap | 193.671 | 181.514 | 181.526 | 669 / 1,009 |
| 2 | 612 | EOS | 1.541 | 195.859 | 195.578 | 283 / 394 |
| 3 | 1,185 | EOS | 1.747 | 204.702 | 204.695 | 589 / 798 |
| 4 | 1,182 | EOS | 1.733 | 193.715 | 193.354 | 544 / 811 |

The eight candidate turns ranged from 181.04 to 205.67 tok/s, median 195.01. The slowest 64-interval window reached 120.81 tok/s. Median token gaps ranged from 6.20 to 6.52 ms and the per-turn 95th percentiles ranged from 13.62 to 14.64 ms. The [verification counts](../benchmarks/v63-rounds.csv) show 2,085 accepted proposals out of 3,012, 2,429 verification rounds, 615 rollbacks and 504 draft skips per process.

| 150K in run order | Prefill s | TTFT s | Wall s | Pooled tok/s | Slowest reply | Below 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control A, repeat | 145.790 | 147.107 | 167.134 | 314.734 | 300.421 | 0 |
| Candidate A | 145.185 | 146.495 | 166.665 | 313.603 | 295.074 | 1 |
| Candidate B | 145.503 | 146.816 | 166.587 | 313.694 | 299.877 | 1 |
| Control B | 146.792 | 148.110 | 168.112 | 312.824 | 298.878 | 1 |

Each complete fixed process generated six replies from the same 150K prompt with a 512-token cap. All six reached EOS. The candidate averaged 6.302 s loading the model, 9.299 s in full setup and 24.6 ms tokenizing. Its mean TTFT was 146.656 s and mean wall time was 166.626 s. Across twelve replies it ranged from 295.07 to 371.37 tok/s, median 310.83. The slowest window reached 222.04 tok/s. Each process accepted 1,624 of 1,944 proposals over 507 rounds with 160 rollbacks and zero draft skips. The full processes averaged about 12.79 visible tok/s.

## Correctness and headroom

The [validator](../tools/trials63.py) compared model and draft hashes, settings, CUDA libraries, all prompt and tool input bytes, output token IDs, rendered bytes, stop states and task checks. Both arms reproduced v62's target IDs and verification schedules, including all per-width proposal and acceptance counts. Target fallback counts were zero. All four review cue checks passed each time. The outputs retain the [known limitations of the fixed exercise](PACKED_ACTIVATIONS.md#correctness-and-scope). These two workloads cannot establish general coding quality. The near-250K ledger, rollout and hot-expert workloads still need a candidate that passes the primary gates.

The first 150K control completed one reply with 692 MiB free. After prefix restoration, the next reply hit the 640 MiB CUDA headroom guard. The failed check logged no exact free byte count. Its prefill took 146.366 s. We kept the failure, repeated the complete control using the same executable and settings, and kept the threshold unchanged. Windows later reused that process ID. The timeline checks non-overlapping starts and ends across all nine attempts. The cause of the transient drop remains unknown.

[Hardware samples](../benchmarks/v63-hardware.csv) show a minimum of 808 MiB CUDA headroom across completed candidate review replies and 686 MiB across candidate fixed replies. The latter leaves only 46 MiB above the guard. Sampled peak device use reached 23,194 and 23,316 MiB. WDDM peak dedicated usage reached 22,793 and 22,915 MiB respectively. Peak reported shared memory was 23,592 MiB for both. Shared memory includes host mappings. The samples alone cannot rule out occasional paging. Review working sets stayed below 49 GiB. At least 66 GiB of host RAM remained available.

During candidate prefill, median GPU utilization was 100% at 1,350–1,380 MHz and 294–306 W across runs. Peak sampled temperature across phases was 79.03 °C. The process used 0.071–0.085 CPU cores on average during prefill and about one core during the first reply. PCIe negotiated Gen 3 ×8. Review prefill RX peaked at 10,979,443 KiB/s while median RX was only 16,552–16,894 KiB/s. Requested expert and KV traffic during review generation stayed at 18.774 GB and 3.649 GB per session. These are logical requests. Bus samples include additional traffic.

## Which projections changed

The [v63 build](https://github.com/notmike101/qraft/commit/1e0e3c5edbbfc0e62baa9f827e0d80c05de46d65) has two independent switches. In the full-process comparison we enable both together. Both settings use the [v62 draft rule](DRAFT_SKIPS.md), the same graph settings, the full target sampler, 26,624 draft rows, the same quantized weights and all routed experts. There is no saved state before the opening request.

- `--residual-q8` groups the same feature across four prompt positions. It covers packed 256- and 240-position batches. The first residual product writes all 260 outputs, including four injection values. The next product reads the first 256 floats of each row with the original stride of 260. Earlier attention work has finished with the routed scratch buffer on this stream. During shared expert execution the routed result must survive until the weighted sum, so the staging area moves to the free projection scratch. Gate and up read the same staged input. Down stages the activated values separately. This requires no additional persistent GPU buffer.
- `--narrow-q8` changes only single-position verification. DeltaNet uses two output rows per warp with scale broadcasts. Sparse attention uses eight threads per output row. Each thread loads four adjacent weights, keeps four separate FP32 accumulators and completes the low two steps of the original reduction locally. This preserves the addition order. Two-position verification keeps the previous joint projection.

The engine checks shapes and packed layout before dispatch. Other batch sizes, the final residual block and the large attention products retain their earlier paths. Both switches default off. Use the [reproduction instructions](../benchmarks/README.md#v63-grouped-q8-projections) to compare settings with a single executable.

## What the individual kernels saved

[Prompt tests](../tests/residual_arms.cuh) covered seven weight shapes and two batch sizes. [Verification tests](../tests/input_q8.cu) covered two projection families at one and two positions. We tried 20 alternatives plus the control for each. Every candidate first had to match the reference output bits and guard regions. The residual test filled the four unused input slots with NaNs to catch an incorrect stride. Across four seeds, candidate checks covered 1,330,867,200 prompt output floats and 5,176,320 verification output floats. The isolated shared-up test uses one real matrix. The gate/up pair sharing one staged input is exercised in the full engine.

[All timings](../benchmarks/v63-tiles.csv) include grouping the input where needed. Each prompt sample uses six rotating weight copies, each verification sample uses 64 calls across four copies. The order alternates on successive passes. For each seed and order, take the median time per arm, then calculate the percent of control time saved. The table gives the median of those eight paired percentages, with the worst pair in parentheses. Positive values mean less time.

| Prompt product | Arm | 256 positions | 240 positions |
| --- | ---: | ---: | ---: |
| Residual 8,192 → 260 | 7 | 0.81% (0.54%) | 2.31% (1.39%) |
| Residual 256 → 8,192 | 3 | 9.25% (9.00%) | 9.20% (3.55%) |
| Shared 2,048 → 512 | 14 | 7.45% (5.14%) | 8.77% (4.65%) |
| Shared 512 → 2,048 | 2 | 4.79% (2.92%) | 6.53% (5.48%) |
| DeltaNet 2,048 → 12,288, unchanged | 14 | 4.45% (−3.02%) | 1.57% (−8.04%) |

Changing the launch order of the large DeltaNet product produced variable results. The same geometry change for the large query and output products also lacked a consistent gain. We kept all three existing paths.

| Agent projection | Positions | Arm | Median saved | Worst pair | Used |
| --- | ---: | ---: | ---: | ---: | --- |
| DeltaNet | 1 | 3 | 3.11% | 0.20% | Yes |
| DeltaNet, two adjacent weights | 1 | 12 | 2.31% | 2.11% | No |
| DeltaNet | 2 | 4 | 0.41% | 0.06% | No |
| Sparse attention | 1 | 17 | 12.37% | 11.90% | Yes |
| Sparse attention | 2 | 19 | −4.80% | −5.02% | No |

[Nsight Compute](../benchmarks/v63-compute.csv) counted 52.43 million warp instructions in the original residual expansion and 47.91 million in the grouped product, before staging. The shared up product dropped from 24.11 million to 19.99 million instructions, while registers per thread rose from 96 to 168. The shared down product used more global load sectors, 9.04 million versus 5.51 million. No captured kernel issued local load sectors.

For single-position sparse attention, global load sectors fell from 3.10 million to 1.22 million. DRAM throughput rose from 73.12% to 82.69% of peak. The two-position version also reduced load sectors, yet slowed down and used 57 registers per thread versus 39. DeltaNet at one position cut load sectors from 4.15 million to 2.42 million and increased instructions from 5.18 million to 6.90 million. These counters describe individual kernels. Stream overlap and the fraction of each request spent on them determine the end-to-end effect.

## Why the individual wins barely moved streaming speed

A separate [Nsight Systems replay](../tools/session63.py) used the same opening, tool inputs, binary and seeds. The [draw audit](../benchmarks/v63-audit.csv) found zero changes in recorded target mass, feature hashes, proposal matches, confidences or scheduling across the 4,515 positions. The [target trace](../benchmarks/v63-targets.csv) matched the v62 ordering and launch counts for all 2,429 rounds.

The [exclusive-time calculation](../benchmarks/v63-verification.csv) charges an interval to a kernel only when that kernel ran alone. If multiple kernels ran together, the interval goes to one overlap bucket. Coverage is checked against the union of busy intervals inside each verification range. This accounts for concurrency but cannot establish how the schedule would change if one kernel disappeared.

| Width-one input | Calls | v62 summed ms | v63 summed ms | v62 exclusive ms | v63 exclusive ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeltaNet | 28,320 | 942.52 | 922.07 | 940.82 | 920.28 |
| Sparse attention | 9,440 | 282.68 | 242.50 | 25.29 | 0.005 |

The two products occupied **45.82 ms less exclusive time** across the separate traces. Nearly the whole 242.50 ms of sparse-attention input work overlapped other kernels. This helps explain why a 12% reduction on that individual product had so little effect on the session. In unprofiled runs, mean total verification time moved from 20.579 to 20.577 seconds.

Widths one and two accounted for 944 and 889 rounds. The largest remaining exclusive costs across all widths were the tiled expert gate at 1.974 s, joint input at 1.687 s, expert down projection at 1.488 s and residual projection at 1.146 s. Another 1.199 s had multiple kernels active. The whole conversation generated only 1.86 visible intervals per round, versus 4.19 in the fixed exercise.

## Where prefill time went

In the [four traced layer sweeps](../benchmarks/v63-sweeps.csv), 751 full chunks covered 192,256 tokens. The unprofiled [request progress](../benchmarks/v63-chunks.csv) also includes the last 318 tokens. The sweep intervals spanned 192.732 s under profiling. Kernels were active for 190.674 s. Host-to-device copies moved 29.636 GB in 4.607 s, with 85.49% overlapping GPU kernels. Only 0.669 s of copy time was outside kernels. Host row gathering occupied 0.376 s and may overlap other work. Moving those transfers alone cannot close the 57.23 s opening gap.

[Per-product profiling](../benchmarks/v63-products.csv) uses the reduction length as well as the grid dimensions because different matrices can launch with the same grid. The [full list of shapes](../benchmarks/v63-shapes.csv) retains the batch geometry.

| Summed GPU kernel time across sweeps | v62 s | v63 s |
| --- | ---: | ---: |
| Residual down and up | 19.345 | 17.048 |
| Shared gate, up and attention K/V | 5.786 | 5.222 |
| Shared down | 2.187 | 2.023 |
| Staging for all grouped Q8 products | 0.330 | 1.826 |
| Unchanged large attention products | 48.948 | 50.068 |
| Total of the above | 76.596 | 76.187 |

Additional grouping cost 1.496 s in the trace. Combining the activated residual output and the next layout conversion is worth testing. The unchanged large projections also varied by over a second across captures. These diagnostic totals differ from the elapsed time saved in the paired trials. Use the unprofiled results for comparisons.

## Next experiment

The primary prefill opportunities are the large Q8 products and routed expert multiplies. In the v63 trace, `matrixExpert` and `routedTile` together consumed 67.797 summed seconds. Compare the current kernels with variants that reuse activations across rows, include all conversion time, and keep the FP32 reduction order. Check the activation-heavy residual stage for a fused conversion before adding more separate staging passes.

On the review, streaming took 23.472 s on average. The next table holds the measured time outside verification and the round count fixed. It estimates the verification cost required to reach each rate. A change in proposal acceptance or schedule requires a new measurement.

| Target tok/s | Seconds to save | Allowed mean verification ms/round | Reduction in verification time |
| ---: | ---: | ---: | ---: |
| 225 | 3.423 | 7.062 | 16.64% |
| 250 | 5.428 | 6.236 | 26.38% |
| 275 | 7.069 | 5.561 | 34.35% |
| 300 | 8.436 | 4.998 | 41.00% |
| 316.322 | 9.212 | 4.679 | 44.77% |

The two changed inputs together occupy less than one second of exclusive time. Meeting the 300 tok/s target requires a wider improvement. Prioritize the gate and down products at widths one and two alongside lossless ways to increase useful tokens per round. Keep the live scheduler independent of future prompts and answers. Repeat both orders and retain the failed starts before deciding whether to move the defaults.
