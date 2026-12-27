# Six chunks of routed work per expert dispatch

The [equal-length strips](PREFILL_GRAPHS.md#four-and-six-chunks-on-equal-input) suggested that grouping 1,536 positions instead of 1,024 could save about 1.6 seconds of routed work on the long review. This study tests that idea in the [standalone engine](https://github.com/notmike101/qraft/commit/788a53f0d8c3c0d21833be639d68b660c824a965). The control and candidate use the same binary, fused activation and [retirement of prefill graphs](PREFILL_GRAPHS.md). Only the candidate sets `--six-chunks`. The [qualified v57](PACKED_ACTIVATIONS.md) and v4-slim paths remain available.

## How six chunks fit

[The sweep planner](../src/engine.cuh) still advances the attention or recurrent state in groups of 256 consecutive positions. The router and feed-forward work for layers 2–39 can then process all six chunks together. The router keeps all eight ranks and the shared expert. The code scatters each result to the original stream and position. Layers 0–1 and any incomplete group use single chunks. The final prompt tail retains its existing dispatch. A separate CUDA graph key identifies each six-chunk layer.

The larger group reserves 44 MiB in the 210 MiB staging area for four extra residuals and six inputs. Two more residuals use existing scratch. That leaves 166 MiB of staging and 88 permanent slots, down from 91. [Capacity checks](../tools/window72.py) and [observed sweep counts](../tools/sweep74.py) cover both openings. Moving the internal boundaries does not add a full sweep.

| Opening | Full chunks per sweep, four | Full chunks per sweep, six | Six-chunk groups across layers | Unchanged swept weight bytes |
| --- | --- | --- | ---: | ---: |
| 150,000 | 269, 195, 121 | 269, 192, 124 | 3,648 | 17,515,413,504 |
| 192,574 | 269, 245, 170, 67 | 269, 242, 170, 70 | 4,674 | 29,192,355,840 |

The [fused gate and up projection](../src/fusion_window.cuh) borrows the 133.03125 MiB attention partial buffer after the last attention update. The regular gate input occupies the first 102 MiB. Short tails reuse dead input space only after both regular products finish. The activated values occupy 102–129.5 MiB. Down consumes those values and writes the first 96 MiB. The shared expert places its gate at 96–99 MiB, its transpose at 102–114 MiB and its up and down results at 114–126 MiB. The weighted output can replace the transpose after both readers complete. Routing lists, indices, router scores, coefficients, selections and shared gate weights leave exactly 425,472 bytes unused. The runtime checks this remainder.

## Where the time went

[Nsight Systems](../benchmarks/v74-sweeps.csv) recorded a separate four-turn review. [The earlier four-chunk trace](../benchmarks/v71-sweeps.csv) predates graph retirement. Retirement happens after these sweep ranges. The traces come from different builds and starts, so differences in clocks and other conditions can affect them. The first 751 full chunks cover 192,256 positions. Whole-request measurements also include the last 318 positions, initialization, transition to decode and graph retirement.

| GPU accounting within the four sweep ranges | Four, v71 (s) | Six, v74 (s) |
| --- | ---: | ---: |
| Elapsed sweep spans | 164.326 | 163.475 |
| Union of kernel intervals | 162.761 | 161.930 |
| Grouped gate, up, activation and staging | 25.877 | 24.737 |
| Grouped down | 19.543 | 19.005 |
| Grouped route lists | 0.072 | 0.067 |
| Single-chunk gate, down and lists | 3.376 | 3.875 |
| **All of these routed stages** | **48.868** | **47.683** |
| Grouped Q8 projections | 71.199 | 71.507 |
| Sparse attention tile family | 12.531 | 12.575 |
| Grouped recurrence | 6.046 | 6.077 |
| Host-to-device copies with no kernel running | 0.731 | 0.725 |

[The interval accounting](../benchmarks/v74-timeline.csv) assigns a kernel family time only when no other kernel is executing. It can include overlapping copies. It separates concurrent kernels and intervals without kernels. The grouped products and lists saved 1.68 s. The number of single-chunk layer calls rose from 1,768 to 1,996, giving back 0.50 s. The net saving was **1.185 s** of routed work and **0.851 s** across the complete sweep spans. These are differences between traces, with no inference speed claim.

Both captures contain 29.636 GB of explicit host-to-device and 183.052 GB of device-to-device copies. In v74, 3.874 of 4.599 s of host-to-device activity overlapped kernels. Even eliminating the entire exposed 0.725 s would leave most of the gap to 135 s. These are CUDA copy records. They exclude mapped host reads and cannot quantify the bandwidth contention inside overlapping work.

[Early, middle and late ten-second samples](../benchmarks/v74-periods.csv) put the median 2,048 × 12,288 projection at 1.278, 1.331 and 1.332 ms. The six-chunk 816-block gate grid rose from 4.040 to 4.379 and 4.379 ms. Those samples depend on the active layer, route distribution and clock state. [The full product counts](../benchmarks/v74-products.csv) separate projections that share grid dimensions.

## Does the integrated code match the small test?

[Disassembly fingerprints](../benchmarks/v74-instructions.csv) matched for all 60 selected control functions, seven fused four-chunk functions and all 15 six-chunk functions. Separate Compute Sanitizer memchecks of the Q4_K and Q5_K strips reported zero errors. Each comparison includes 50,331,648 ranked FP32 values per path. [Nsight Compute](../benchmarks/v74-compute.csv) repeated the equal 3,072-position comparisons after the Systems capture. These sums cover all 100 measured kernel launches, including routing, staging and down.

| Gate format | Four → six, summed ms | DRAM read MB | DRAM written MB |
| --- | ---: | ---: | ---: |
| Q4_K | 14.239 → 13.767 | 2,561.45 → 1,959.34 | 446.26 → 448.06 |
| Q5_K | 16.000 → 15.491 | 2,920.65 → 2,235.91 | 445.69 → 448.81 |

The full traced opening matched all 61,623,680 router decisions byte for byte. The [draw log](../benchmarks/v74-checks.csv) matched all 879,547 bytes, with [no mismatches](../benchmarks/v74-audit.csv) in any of the four turns. [Verification ranges](../benchmarks/v74-targets.csv) still contain 944 width-one and 889 width-two rounds out of 2,429. The higher expert reuse in prefill leaves the [cost of narrow verification](../benchmarks/v74-verification.csv) in place.

## v75 Q8 launch geometry

The three largest dense projection shapes together cost 49.42 summed GPU seconds in the v74 review. Could a different ordering make neighboring blocks reuse their inputs? [The probe](../tests/prompt_zip.cu) keeps the existing Q8 data and reduction order. Its control uses four stripes and 128 threads. Seven variants change only the grid. Two more use 64 or 256 threads and adjust the stripe to keep 64 output rows together. Every time includes input packing. The test cycles through four weight addresses and checks the resulting FP32 bits and guard values before timing.

[All 2,400 observations](../benchmarks/v75-grid.csv) cover three projections, 256 and 240 positions, four seeds and ten passes alternating forward and reverse order. [The paired changes](../benchmarks/v75-summary.csv) use the median of five passes per seed and order before comparing each variant with its control. A negative value means less time.

| Projection | Two stripes, 256 positions | Two stripes, 240 positions | 64 threads, 256 positions | 256 threads, 256 positions |
| --- | ---: | ---: | ---: | ---: |
| Gated DeltaNet input | −0.102% | +0.093% | +19.642% | +14.947% |
| Sparse attention input | +0.081% | −0.068% | +19.117% | +14.710% |
| Output | −0.374% | −0.438% | +13.746% | +14.150% |

For 256 positions all widths from eight to 128 stripes regressed in median time. Single-stripe gains were at most 0.359% across both lengths. [Nsight Compute](../benchmarks/v75-compute.csv) found 168 registers per thread in both Gated DeltaNet kernels. Their projection times were 1,078.88 and 1,079.01 µs. FMA activity was 70.46% and 70.48% of sustained peak, with 5.30% and 5.31% of active warp cycles waiting on the long scoreboard. The grid change did little to the instruction mix. **Keep the current launch geometry.** These tests provide no evidence for changing the engine or for a speedup in a full request.

## Why a faster prefill does little for streaming

[Verification accounting](../benchmarks/v74-narrow.csv) covers the Gated DeltaNet and attention inputs and the full target vocabulary projection. For each round, count one read of each packed weight, including its block metadata. Divide by the **summed** kernel time, since using exclusive time for an overlapped kernel would inflate the implied bandwidth. This measures logical reuse. It cannot measure physical DRAM or PCIe traffic. The source shapes are in [the input dispatch](../src/engine.cuh), [joint projection](../src/panel.cuh) and [vocabulary study](TILED_HEAD.md).

| Width | Rounds | Input µs per round | Vocabulary µs per round | Input plus vocabulary µs per evaluated row |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 944 | 1,225 | 470 | 1,695 |
| 2 | 889 | 1,281 | 479 | 880 |
| 3 | 241 | 1,294 | 541 | 612 |
| 4 | 143 | 1,401 | 615 | 504 |
| 6 | 136 | 1,507 | 823 | 388 |
| 8 | 76 | 1,899 | 944 | 355 |

At width one, the Gated DeltaNet input alone implies 831 GB/s of logical weight traffic. The output head implies 888 GB/s. Width two processes another row for just 65 µs more summed time across these projections. That saving only matters if the row is useful. An additional proposal can also require more routing, expert loads, state, sampling and draft work.

Widths one and two account for 2.610 TB of logical weights across these projections. The summed cost was 3.1634 s in v71 and 3.1647 s in v74. In the v74 trace only 2.7639 s ran without another verification kernel active. For example, the width-one attention input had 240.8 ms of kernel time but just 0.36 ms alone. Even halving the duration of the exclusive portions would save only 1.38 s if all other intervals stayed fixed. A useful next experiment must account for **how often** the target visits these weights per committed token. Compare the draft cost and whole verification times before extending a round.

## Full requests

[All eight independent starts](../benchmarks/v74-attempts.csv) ran in the order below. Each process evaluated the whole opening once, with no restored state, then generated its remaining replies using the existing state. [Request timings and hashes](../benchmarks/v74-trials.csv) retain the original precision. The model column measures the model loader within setup. TTFT starts at the request, while process wall includes setup and all replies. Follow-ups include their first-token waits. Rates use visible token intervals pooled over elapsed streaming time.

| Run | Model s | Setup s | Tokenize ms | Prefill s | Cold TTFT s | Process s | Pooled tok/s | Slowest | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent74-cache-six74 | 6.219 | 7.726 | 105.655 | 164.868 | 166.292 | 206.833 | 193.379 | 182.64 | 149.324 |
| agent74-cache-four74 | 6.256 | 7.789 | 99.270 | 167.544 | 168.973 | 209.864 | 192.587 | 181.12 | 149.381 |
| v74-four74 | 6.368 | 9.315 | 26.411 | 128.661 | 129.982 | 150.003 | 314.380 | 298.81 | — |
| v74-six74 | 6.088 | 9.067 | 25.007 | 128.656 | 129.962 | 149.667 | 313.615 | 299.27 | — |
| v74-six74b | 6.273 | 9.638 | 24.964 | 129.071 | 130.385 | 150.571 | 313.642 | 300.23 | — |
| v74-four74b | 6.316 | 9.289 | 24.128 | 130.475 | 131.796 | 151.677 | 313.755 | 298.47 | — |
| agent74-cache-four74b | 6.206 | 7.684 | 96.917 | 172.855 | 174.278 | 215.099 | 192.521 | 181.29 | 148.938 |
| agent74-cache-six74b | 6.156 | 7.716 | 104.392 | 170.202 | 171.620 | 212.395 | 192.299 | 181.50 | 148.778 |

At 150K the change saved **0.006 and 1.404 s** of prefill. Mean prefill moved from 129.568 to 128.864 s, TTFT from 130.889 to 130.174 s and process wall from 150.840 to 150.119 s. Streaming dropped from 314.067 to 313.628 tok/s. The 12 six-chunk replies ranged from 299.270 to 366.187 tok/s with a median of 310.514. One fell below 300, versus two in the control. Warm TTFT had a median of 0.414 ms and maximum of 0.578 ms with six chunks.

In the review the paired savings were **2.676 and 2.652 s**. Mean prefill moved from 170.199 to 167.535 s, cold TTFT from 171.626 to 168.956 s and process wall from 212.481 to 209.614 s. Streaming moved from 192.554 to 192.837 tok/s. The eight candidate turns ranged from 181.501 to 206.142 tok/s with a median of 195.072. [Follow-ups](../benchmarks/v74-waits.csv) moved from 149.159 to 149.051 tok/s, with six-chunk median TTFT 1.736 s and maximum 1.755 s. The longer prefill group does not improve follow-up processing.

All arms matched their reference on prompt history, generated IDs, rendered bytes, seeds, task checks, EOS and stopping positions. Each review retained all 4,515 visible tokens through 199,194 occupied positions. [Per-width records](../benchmarks/v74-rounds.csv) cover 2,429 rounds, 3,012 proposals, 2,085 accepted and 615 rollbacks per review, with 18.774 GB of expert fills and 3.649 GB of KV demand. The corresponding fixed counts were 507, 1,944, 1,624 and 160 with 1.744 and 0.517 GB. Warm hits did not rerun prefill.

## Clocks and decision

[The observed prefill windows](../benchmarks/v74-power.csv) had mean GPU utilization of 99.74–100%. [The driver](../benchmarks/v74-clock-summary.csv) indicated software thermal slowdown on 2,294 of 2,310 prefill samples, hardware thermal slowdown on one and idle on five. Mean SM clocks were 1.05% and 0.95% higher in the six-chunk review runs. The integrated clock counts were 0.54% and 1.15% lower. In the fixed pairs mean SM clocks changed by −0.63% and +0.53%, with clock counts down 0.72% and 0.35%. These integrations cover only the intervals between the sampled polls. They cannot isolate the cause of the full wall-time difference. The host had at least 66.78 GiB available in the [recorded samples](../benchmarks/v74-hardware.csv).

[Graph retirement](../benchmarks/v74-settings.csv) remained inside prefill and took 4.98–7.08 ms. The minimum free VRAM at reply boundaries fell from 696 to 680 MiB at 150K and from 826 to 808 MiB on the review. All completed with the unchanged 640 MiB guard.

**Retain as an experiment.** The shorter cold opening repeated in both orders, with a near-tie at 150K in the first pair. At these means another 28.86 and 32.54 seconds must come off prefill. Fixed throughput, the slowest fixed reply, agent generation and follow-ups all missed their gates. The near-capacity qualification and independent task set stay reserved for a candidate that clears these earlier gates. [Replay the measurements](../benchmarks/README.md#v74-six-chunk-expert-dispatch).
