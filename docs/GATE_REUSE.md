# Can one decoded expert serve more routes?

[Performance goal](PERFORMANCE_GOAL.md) · [Eight-chunk schedule](EIGHT_CHUNKS.md) · [Reproduction](../benchmarks/README.md#v183-through-v186-routed-gate-reuse)

The [v147 control trace](../benchmarks/v179-timeline.csv) spent 22.138 s in gate panels with no other kernel, copy or clear active. On this path the 32-route grid processes most assignments. Its [summed kernel time](../benchmarks/v147-stages.csv) was 15.986 s across grouped windows in a separate capture. We tested whether decoding Q4_K and Q5_K gate and up weights once could shorten the complete routed operation.

## v183 counting available work

The [window counts](../benchmarks/v183-tiles.csv) use the exact 192,574-token review route capture. Layers 2–39 use 93 eight-chunk windows and one six-chunk remainder per layer. The first two layers, one single chunk and final 318 tokens are outside the grouped paths. The [audit](../tools/tiles183.py) reconstructs each sweep, matches the [v145 counts](../benchmarks/v145-groups.csv) by layer and checks the v147 schedule. Each assignment is one token and one selected expert. Each 32-route panel contains 29–32 active assignments. Products include padded positions. Only active routes contribute to the final scatter. The experiments preserve all eight selected experts per position.

| Start | Chunks | Windows per layer | Assignments | Padding | 32-route panels | Pairs of panels | Fully populated pairs | Active assignments in pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 39 | 24,281,088 | 539,072 | 638,836 | 262,813 | 254,909 | 16,804,152 |
| 79,872 | 8 | 35 | 21,790,720 | 486,428 | 570,839 | 232,310 | 225,125 | 14,853,268 |
| 151,552 | 6 | 1 | 466,944 | 13,948 | 11,429 | 4,289 | 4,112 | 274,131 |
| 153,088 | 8 | 19 | 11,829,248 | 266,892 | 307,929 | 123,273 | 119,141 | 7,881,122 |

Across the eight-chunk windows, padding occupied 1,292,392 of 59,193,448 scheduled rows (2.18%). Of 904,704 expert and window combinations, 457,128 had no 32-route panel, 174,991 had one, 94,028 had two, 53,417 had three, 81,898 had four to seven and 43,242 had eight or more. The full distribution including partial panels is stored in columns `n0` through `n64`.

Pairing adjacent panels of one expert covers 39,538,542 assignments in **618,396 pairs** in eight-chunk windows alone. The remaining six-chunk work stays unchanged. Prorating each window's recorded 32-route time by its paired panel fraction gives 12.925 s associated with paired panels before implementation costs. This estimate assumes equal time per panel and uses summed kernel durations. It is not a measured reduction in request time.

## Experimental design

Each [standalone test](../tests/group_span.cu) uses 6,144 positions in three eight-chunk windows, actual model weights, five frozen route strips, eight layers, two seeds and generated FP32 input activations. Six additional patterns per layer and seed cover skew and list limits without entering timing. These are routed operation tests. They do not load an inference session or measure TTFT.

The control uses v147's 32-, 16-, eight- and four-route grids. All 19 control kernel fingerprints, including list construction, staging, tails and down, match v147 in each binary. Each candidate reuses the unchanged smaller grids. Every check compares the gate activation buffer byte for byte with a fresh control on the same atomic insertion order, including the poisoned unused space. The full down projection and scatter must separately match all 100,663,296 FP32 outputs against an independently built control list. Each run checks list bounds, scratch fences and at least 640 MiB of free VRAM. No timing sample includes host comparisons.

The three arms run in all six orders twice per strip. Each CUDA event covers three complete strips including routing lists, staging, gates, SiLU, down, tails, scatter and any extra cache work. The CSV reports the elapsed time divided by three. Each cell compares candidate and control medians at one seed, layer and offset. The separate order comparisons use six samples per arm. Each format has 40 cells. The tests use the RTX 3090 without clock overrides. Compare within a process. The first harness eagerly constructed an error string for each FP32 finiteness check. Later builds construct it only on failure. That work was outside the events and changed the idle time between cases. After the host checks and launch helpers were revised, clean builds of v184 and v185 matched all 26 archived GPU instruction fingerprints per build and passed fresh checks on both formats. The tables retain the original timings.

## v184 adjacent panels

The [joined schedule](../tests/linked_gate.cuh) builds the same pair indices as v147, then picks one 64-route group for every two adjacent 32-route panels of a single expert. The last group can have 61–64 assignments. An unpaired panel runs in a separate 32-route grid. The original down schedule, output locations, reduction tree and FP32 term order stay fixed.

* **Direct.** One warp owns one channel for all 64 assignments. It decodes half as many weight rows as the control and doubles activation references. Over the review this trades 1.297 trillion fewer weight reconstructions for 83.0 TB of extra logical activation reads.
* **Exchange.** Two warps each decode one channel and exchange decoded FP32 gate and up rows. Each evaluates two channels over 32 assignments. They alternate two 8 KiB shared buffers. Eight barriers per thread block protect visibility and reuse. The model adds 15.56 TB of shared-memory traffic and 633 million block barriers across eight-chunk windows.

Each variant keeps 128 FP32 accumulators per thread. Logical bytes measure references before caching. They cannot be added to measured DRAM or PCIe traffic.

### Measured costs

| Design | Q4_K median time change (range) | Q5_K median time change (range) | Faster cells |
| --- | ---: | ---: | ---: |
| Direct | +13.89% (+11.70 to +17.17%) | +11.22% (+9.47 to +13.55%) | 0/80 |
| Exchange | +6.24% (+4.21 to +8.41%) | +4.11% (+2.63 to +5.78%) | 0/80 |

[Timing samples](../benchmarks/v184-strip.csv) · [By seed, layer, position and order](../benchmarks/v184-summary.csv) · [Compute](../benchmarks/v184-compute.csv) · [Control fingerprints](../benchmarks/v184-instructions.csv)

For Q4_K, the main and leftover grids together dropped from 3.965 billion warp instructions to 3.809 billion with direct loads and 3.656 billion with exchange in the three profiled windows. Direct global load sectors rose from 2.682 to 4.740 billion. The direct Q5_K grid also issued 16.71 million local load and 16.71 million local store sectors. Exchange avoided spills on both formats, yet long-scoreboard stalls on the main Q4_K grid rose from 19.51% to 46.95% and issue activity fell from 66.65% to 49.09%. The corresponding Q5_K values moved from 21.32% to 45.63% and from 67.03% to 49.98%. The remaining Q4_K gate and up kernels kept their original schedule.

Both formats lost in either order. Reject both variants. Two single-job CPU builds of the next probes overlapped portions of the first process. The second process ran without that build and reproduced all 40 losses per arm. No other GPU benchmark ran concurrently.

## v185 moving the first loads

The v184 exchange kernel issued only two 128-bit global loads before its barrier, both weight headers. This left the first activation read on the far side of the wait. The [static instruction audit](../benchmarks/v185-issue.csv) disassembles the tested executables and counts their wide global loads and shared stores relative to the block barrier. The counts describe instruction order, not runtime latency.

* **Early inputs.** Load the first two groups of eight activation vectors before publishing the current decoded weight rows. Both formats have 18 wide loads before the barrier.
* **Next header.** Publish the first decoded weights once. For subsequent steps, load the next compressed weights and the first eight activation vectors before waiting for the current buffer. Then publish into the other buffer, whose previous readers have finished. Both formats have 12 wide loads before the barrier. The final step reads no weights beyond the tensor.

Both variants retain eight barriers, the same shared storage, one original down schedule and the two-warp ownership model.

### Measured costs

| Design | Q4_K median time change (range) | Q5_K median time change (range) | Faster cells |
| --- | ---: | ---: | ---: |
| Early inputs | +1.91% (+0.93 to +2.76%) | +1.24% (+0.37 to +2.59%) | 0/80 |
| Next header | +5.61% (+4.21 to +6.97%) | +3.76% (+2.18 to +4.42%) | 0/80 |

[Timing samples](../benchmarks/v185-strip.csv) · [By seed, layer, position and order](../benchmarks/v185-summary.csv) · [Compute](../benchmarks/v185-compute.csv) · [Control fingerprints](../benchmarks/v185-instructions.csv)

Early inputs lowered average long-scoreboard stalls relative to v184 exchange to 36.01% on Q4_K and 37.25% on Q5_K. The v185 controls were still lower at 19.48% and 21.78%. Both v185 variants used 255 registers per thread and had zero local load and store sectors. The early-input grids, including unmatched panels, took 10.90 and 11.26 ms in the profiled strips against 10.36 and 10.82 ms for the controls. The same direction held in unprofiled complete strips even when the candidate ran first. Reject both variants.

## v186 temporary cache for the three busiest experts

[Cache implementation](../tests/expanded_gate.cuh) · [Coverage calculation](../tools/coverage186.py)

A temporary FP32 plane holds all gate and up weights of a single expert (8 MiB). Each window ranks experts by the number of active 32-route panels after routing. Lower expert index breaks ties. The top three planes, metadata, alignment and a guard consume 25,169,152 bytes in the unused end of the attention workspace, leaving 7,978,240 bytes of that loan at the smaller fixed capacity. There is no permanent allocation, no use of future routes and no change to checkpoint precision. All compact weights remain available for cold experts, tails and down. The CPU independently checks the three selections, hit and miss lists and original indices.

| Weight type | 32-route panels | Cache hits | Coverage | Preparation GB | Extra logical weight reads GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 882,831 | 141,835 | 16.07% | 58.73 | 1,022.48 |
| Q5_K | 634,773 | 83,559 | 13.16% | 43.88 | 580.47 |

These are modeled byte counts from the [v183 distributions](../benchmarks/v183-tiles.csv) across the eight-chunk windows. Preparation counts reading the selected compact planes and writing the FP32 results. Additional reads assume one full plane reference per hit. DRAM traffic depends on reuse. No extra CPU transfers are required during timed execution.

The full grid processes all 512 channels of one panel before the next panel. The banded grid visits 32 channels across every selected panel before the next 32 channels. Both include selection, expansion, all misses, down and scatter in the measurement.

### Measured costs

| Design | Q4_K median time change (range) | Q5_K median time change (range) | Faster cells |
| --- | ---: | ---: | ---: |
| Full grid | +1.70% (−0.13 to +3.59%) | +0.835% (−3.39 to +1.97%) | 4/80 |
| Channel bands | +2.27% (+0.09 to +5.45%) | +1.51% (+0.24 to +3.23%) | 0/80 |

[Timing samples](../benchmarks/v186-strip.csv) · [By seed, layer, position and order](../benchmarks/v186-summary.csv) · [Compute](../benchmarks/v186-compute.csv) · [Control fingerprints](../benchmarks/v186-instructions.csv)

Nsight Compute measured the three windows starting at token 130,816. The control column includes the main 32-route gate grid. Each cache column includes selection, expansion, hits and misses. Times sum the profiled kernels. Use the unprofiled table above for the complete routed operation.

| Layer and format | Metric | Control | Full grid | Channel bands |
| --- | --- | ---: | ---: | ---: |
| 2, Q4_K | DRAM reads (MB) | 854.23 | 1,330.35 | 1,445.50 |
| 25, Q5_K | DRAM reads (MB) | 951.75 | 1,528.03 | 1,678.05 |
| 2, Q4_K | Kernel time (ms) | 10.404 | 10.745 | 10.920 |
| 25, Q5_K | Kernel time (ms) | 10.845 | 11.230 | 11.417 |

Even with selection and expansion excluded, the full grid spent 10.602 ms on Q4_K hits and misses and 11.083 ms on Q5_K. Both exceeded the corresponding control. The four faster cells included one Q4_K and three Q5_K cases. None repeated at the same layer and position across seeds. Reject both cache schedules. This result concerns temporary FP32 expansion on the GPU. It does not measure the PCIe cost of changing compact expert residency during decoding.

## Decision

Across the three builds, 8,640 unprofiled samples yielded 480 matched comparisons for six designs. Only four comparisons favored a candidate. All activation and ranked output checks passed. Compute Sanitizer reported zero errors in six format checks. The Nsight Compute exports cover 708 kernel launches. Keep v147 dispatch unchanged. No design earned a full request or held-out workload run, a prerelease or a stable release. The [latest request measurements](PERFORMANCE_GOAL.md) still come from v179.
