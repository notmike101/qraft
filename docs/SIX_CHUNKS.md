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
