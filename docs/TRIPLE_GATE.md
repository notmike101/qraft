# Sharing a gate projection across three regular tiles

[Earlier route counts](OPTIMIZATION_ROADMAP.md#v118-three-tile-gate-screen) · [Probe](../tests/triple_gate.cuh) · [Strip harness](../tests/group_span.cu) · [Offline checks](../tools/triple119.py)

## Question and controls

A routed expert may have three regular tiles left after processing all full groups of four. On the frozen review this happened 196,623 times. Processing 24 assignments together could decode the same gate and up weights once instead of twice. Pricing by live group counts in the v117 Systems trace suggested 0.495 s of savings before overhead. The price assumes proportional cost per live tile. Test that assumption on complete expert strips.

The existing schedule groups 29–32 assignments, then handles the remainder using width 16, eight and four. The probe changes the case with 21–28 left. It runs the first 21–24 as a single padded width-24 group. Any remaining short tile of one to four still runs separately. All eight routed experts execute. The final pair and single indices for each triple remain adjacent in the original tile list. The new scheduler appends their indices to the corresponding two down lists in matching order. Down still consumes a 16-route panel and an eight-route panel and writes each contribution to its original token and rank. The extra count fits within the original rounded allocation.

Each warp handles two gate and two up rows. [The product](../src/routed_tiles.cuh) keeps the original FP32 accumulator order and XOR reduction. Two 32-lane reductions cover the first 16 assignments. A third reduces the last eight, using upper lanes for up values. The regular width-32 product, short tails and all down kernels stay unchanged.

Each build contains its own v117 control. [v119 instructions](../benchmarks/v119-instructions.csv) and [v120 instructions](../benchmarks/v120-instructions.csv) match v117 on all 30 shared six-chunk kernels. Only the two new width-24 kernels differ between builds. The second build also avoids constructing an error string on every successful CPU finiteness check outside the timed region.

## Measurements

Both binaries use eight layers (2, 7, 16, 23, 24, 25, 32, 39), real packed weights, synthetic FP32 inputs and frozen review expert IDs at five starting positions. A sample averages three executions, each covering two six-chunk windows or 3,072 positions. CUDA events include list construction, staging, gate and up, activation, down and ranked scatter. Ten passes alternate order. Compare the medians of five passes for each order within a process, layer and starting position. The two orders share a process. These are paired strip comparisons, not independent requests.

Each seed also runs seven constructed boundary distributions per layer. The new maximal case gives 192 experts 56 assignments and 64 experts 24 each. All 256 need a triple, and 192 also need a quad. The audit checks list capacities, paired index alignment and all assignment counts from zero to 1,536. Each strip compares 50,331,648 FP32 rank outputs bitwise to its finite control and checks fences. The captured cases run separately under Compute Sanitizer and Nsight Compute on layers 2 and 25 at offset 130,816.

## The register limit changed the result

[First build samples](../benchmarks/v119-strip.csv) · [Paired medians](../benchmarks/v119-summary.csv) · [Compute counters](../benchmarks/v119-compute.csv) · [Revised samples](../benchmarks/v120-strip.csv) · [Revised medians](../benchmarks/v120-summary.csv) · [Revised counters](../benchmarks/v120-compute.csv)

All 384 comparisons of full ranked outputs passed across the four processes. Compute Sanitizer memcheck reported zero errors for all four captured cases. Negative changes below mean less time for the complete strip.

| Build | Gate / down | Faster comparisons | Median | Range | Control first / candidate first |
| --- | --- | ---: | ---: | ---: | ---: |
| v119 | Q4_K / Q5_K | 0/40 | +0.641% | +0.418 to +1.140% | +0.681 / +0.620% |
| v119 | Q4_K / Q6_K | 0/40 | +0.563% | +0.418 to +0.692% | +0.566 / +0.558% |
| v119 | Q5_K / Q6_K | 0/80 | +0.971% | +0.615 to +1.973% | +1.000 / +0.953% |
| v120 | Q4_K / Q5_K | 26/40 | −0.147% | −4.027 to +3.648% | −0.034 / −0.228% |
| v120 | Q4_K / Q6_K | 37/40 | −0.394% | −3.685 to +5.193% | −0.372 / −0.479% |
| v120 | Q5_K / Q6_K | 63/80 | −0.444% | −6.918 to +6.339% | −0.263 / −0.986% |

The initial launch bound requested three blocks of 128 threads per SM. Nsight Compute reported 168 registers/thread. Over the two captured windows, Q4_K residual gate DRAM reads fell from 540.66 to 447.87 MB. Local load/store sectors rose from zero to 5.18 / 5.50 million. Q5_K went from zero to 5.28 / 5.94 million. Residual grid time increased for both formats. Reject this version.

The second build requested two blocks, allowing 255 and 254 registers/thread for the Q4_K and Q5_K triples. Occupancy dropped to 16.4% and 16.5%. Local load and store sectors returned to zero. The residual grids took 1.731 versus 1.724 ms on Q4_K and 1.914 versus 1.876 ms on Q5_K. In the profiler, summed kernel time across the whole strip increased on Q4_K and decreased on Q5_K. The separate event medians favored v120 in both orders on both seeds. Advance v120 to a full-request test. The gains are small relative to earlier request variation. No change to defaults.
