# Writing activated experts directly into the down projection

[Goal](PERFORMANCE_GOAL.md) · [Four-chunk control](FOUR_CHUNKS.md) · [Basalt research](PAIRED_LOADS.md) · [Replay instructions](../benchmarks/README.md#v71-activated-expert-panels)

## Why try the joint warp again?

The [v70 comparison](PAIRED_LOADS.md) found that sharing an input across gate and up saved DRAM reads but nearly doubled global store sectors. A warp wrote to two separate planes at scattered ranks. The next kernel immediately read those planes, applied the activation and repacked the result for down. We tested whether producing that last layout directly could remove enough stores to pay for the extra work. We also tested whether dispatching fewer empty blocks was worthwhile at the same tile sizes.

The [v69 sweep](../benchmarks/v69-shapes.csv) measured 25.26 seconds of routed tiles across all batch sizes. That sets a scale for this change. Even a 4% saving on all those launches would account for only about one second of the 37.80 seconds still needed on the review.

## How the experimental switch works

- The router still chooses all eight ranks. The ordinary list builder groups them by expert. [One warp](../src/fusion_window.cuh) walks this list in order. It records the first tile of each adjacent pair and any unpaired regular tile. Two regular tiles exist when at least 13 routes remain. Short tails occupy their usual separate list.
- Each regular tile can waste at most three positions, once per expert. At 1,024 tokens there can be at most (8,192 + 3 × 256) / 8 = 1,120 regular tiles. We reserve 560 pair indices and 256 single indices. Two counts bring the storage to 3,272 bytes. Down uses the original list. Skipped blocks in the new grids still count toward the measured time.
- Both matrices read the same staged FP32 inputs. Q4_K also stages its short tails in the fused variants. Within [the projection](../src/routed_tiles.cuh), half of the rows use each plane. Each dot product retains its original sequence of dequantization, multiply-adds and XOR reduction. The lanes owning four adjacent positions write four components of the next input. A 32-dot warp exchanges one result across its two halves. A 64-dot warp reduces the two planes separately.
- Every published component uses the original `silu(gate) * up` expression. Unused padding has a different internal value. The fused path evaluates a staged input for token zero with this tile's weights. The older activation path copied the result at rank zero of token zero. No padded route is scattered to a token. The test checks every occupied component, verifies finite padding and compares **all** ranked down results to an independent reference.
- The [engine](../src/engine.cuh) places the future shared-up buffer after the 64 MiB routed result. This moves the 19.5 MiB activation to 80 MiB, outside the still-live 78 MiB gate input. Index storage comes from the future shared gate. The compute stream finishes all reads before the next use of each buffer. This change needs no extra device allocation, expert slots or transfers. Swept weights use the current bank and its second plane offset. Resident layers use their own original pointers.

## Matched CUDA experiment

The [probe](../tests/fusion_window.cu) reads real routes from eight layers of the frozen review at five positions. It uses the actual weights with seeded synthetic FP32 inputs. This isolates throughput from the model's full activation history. Additional cases hit the same eight experts on every token, spread visits evenly and fill the tail, single and pair lists to their individual limits. The last five cases are checks only. Zero timing rows carry pass −1.

For each schedule, unpacked GGUF kernels produce gate and up, then a separate activation and down product. All four variants must match 4,194,304 live activation floats and 16,777,216 ranked outputs bit for bit. Across two seeds and 160 schedules this checks 640 variant runs. The route list stays fixed across the four variants. Timings start after the shared list construction and end when the activated input is ready. They include compacting where applicable, staging, gate, up and activation. The identical downstream matrix product is checked separately.

The [raw CUDA events](../benchmarks/v71-fusion.csv) use six executions per sample and 12 measured passes with rotated and reversed order. Each [comparison](../benchmarks/v71-fusion-summary.csv) pairs medians of six passes for a seed, layer, start and order. The 80 comparisons per format are correlated within a process.

| Change from original dispatch | Q4_K median time change | Wins | Q5_K median time change | Wins |
| --- | ---: | ---: | ---: | ---: |
| Compact work lists only | −1.055% | 80/80 | +0.053% | 34/80 |
| Direct activation only | −2.044% | 80/80 | +0.796% | 0/80 |
| Both together | −4.227% | 80/80 | −3.439% | 80/80 |

The combined arm took 3.21 ms vs 3.35 ms for Q4_K and 3.43 ms vs 3.55 ms for Q5_K. Q5_K lost every comparison with fusion alone. The joint warp handles half as many output channels, so it sends twice as many blocks through the original width filter. Compacting first matters more with that warp. The two independent effects would give the wrong prediction if added together.

### What Nsight Compute measured

At position 132,352, [the counters](../benchmarks/v71-compute.csv) include **all** kernels from the start of each arm through activation. The control and combined path saw the same fixed route list for that capture. Compute Sanitizer memcheck reported zero errors for both formats in separate runs. Profiler runs left GPU clocks unchanged.

| Format and arm | Kernels | Global store sectors | DRAM read MB | DRAM written MB | Warp instructions, millions | Local load sectors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K control | 8 | 4,550,016 | 693.91 | 112.27 | 1,143.90 | 456,704 |
| Q4_K combined | 6 | 2,731,643 | 593.17 | 82.46 | 1,140.55 | 0 |
| Q5_K control | 9 | 4,793,856 | 779.61 | 113.17 | 1,206.61 | 0 |
| Q5_K combined | 6 | 2,738,044 | 673.36 | 82.45 | 1,214.09 | 0 |

Stores fell by 40% and 43% respectively. The width-16 kernels still used 168 registers per thread with about 25% active warps. The Q5_K path executed slightly more instructions overall. These are device-memory measurements. The experiment does not change host transfer sizes. Full sweeps and request timings determine the practical gain.

### Keeping the control stable

The [SM 86 instruction comparison](../benchmarks/v71-instructions.csv) hashes the instruction bytes after disassembly with `cuobjdump`. An earlier signed index in the common device function altered code generation for 11 control kernels. Using unsigned indices throughout restored the control but changed six new kernels. The final [build](https://github.com/notmike101/qraft/commit/ede65efb7a0d7d1de87bb3acc85d6ce50043d56a) keeps the original CUDA index type on legacy grids and the signed compact index on the new path. All 60 compared control functions match the archived v69 verifier. All seven new functions match the profiled probe. The final test harness builds error strings only on failure to reduce CPU validation time.

## Can a warp reuse Q8 weights across more positions?

The [position span test](../tests/prompt_span.cuh) increases the number of positions served from each decoded group of weights without changing the weights, scale precision, input scaling order or reduction. A full comparison includes input packing and any remaining 16 positions. All variants use the normal 256- and 240-position batches. Each passes the reference bits and guards on three shapes. The [raw timings](../benchmarks/v71-span.csv) use four seeds, two orders, five samples per order and four weight addresses. Compute Sanitizer reported zero errors on the 24-position probe of the largest projection.

All nine variants were slower on median paired time for every shape at both batch sizes. In [the summary](../benchmarks/v71-span-summary.csv), positive changes mean more time. For the 256-position, 2,048 → 12,288 product, two rows by 32 positions cost 36.8–42.1% more and four by 32 cost 10.3–10.4% more. The closest was four by 24 at **+3.60%**. The same setting cost 4.80% more for 2,048 → 8,192 and 8.54% more for 4,096 → 2,048.

The [Nsight Compute capture](../benchmarks/v71-span-compute.csv) shows how timing just one kernel would give a misleading result. The 24-position grid did 240 positions in 1.038 ms, compared with 1.079 ms for **256** positions on the control. Finishing the last 16 positions took a further 0.086 ms and read 27.2 MB of device memory. Both principal kernels used 168 registers per thread. Stalls waiting on long-latency memory dependencies rose from 5.30% to 11.37% in the main grid. Leave the 16-position kernel in place.

## Where the full trace spent time

[Verified prompt routing and sampler data](../benchmarks/v71-checks.csv) matched v69 byte for byte. The four [audit rows](../benchmarks/v71-audit.csv) cover 4,515 visible tokens. The [new Nsight Systems capture](../benchmarks/v71-sweeps.csv) includes 751 full chunks through 192,256 positions. The remaining 318 positions and all setup still count in the unprofiled requests below. All 7,068 four-chunk launches use a compact list and three gate grids. The number of down launches is unchanged.

The [timeline](../benchmarks/v71-timeline.csv) uses the full CUDA template names to identify the four-chunk products even when two kernels have the same grid. Each sweep is split at kernel, copy and memset boundaries. The exclusive column counts intervals with just one kernel running. The last column also excludes concurrent copies and memsets. The columns describe nested intervals and must not be added together.

| GPU work in the four sweeps | v69 summed | v71 summed | v69 exclusive | v71 exclusive | v71 exclusive without copies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate panel through activation | 26.807 s | 25.880 s | 26.802 s | 25.877 s | 25.290 s |
| Down product | 19.680 s | 19.544 s | 19.679 s | 19.543 s | 19.169 s |
| Grouped Q8 | 71.712 s | 71.216 s | 71.696 s | 71.199 s | 69.375 s |
| Sparse attention tiles | 12.599 s | 12.532 s | 12.599 s | 12.531 s | 12.322 s |
| Grouped recurrence | 6.093 s | 6.048 s | 6.091 s | 6.046 s | 5.875 s |

The gate stage went from 59,520 launches to 42,408. Its exclusive time fell by **0.925 seconds**, close to the isolated estimate. The full sweep spans fell from 166.079 to 164.326 seconds. Other work also moved, including 0.497 seconds in unchanged Q8 kernels. The two profiled starts happened at different times. Crediting the entire difference to fusion would overstate the evidence.

Both captures transferred 29.636 GB host-to-device and 183.052 GB device-to-device in these ranges. Explicit host-to-device transfers with no kernel running accounted for 0.728 and 0.731 seconds respectively. This includes time that could overlap other transfers. The trace assigns 0.039 seconds to simultaneous kernels in each run. The v71 sweeps spent 0.370 seconds without a kernel, memcpy or memset. The trace describes observed concurrency. It cannot measure the request-time effect of removing contention.

In [the verifier](../benchmarks/v71-verification.csv), 944 rounds used one position and 889 used two of the 2,429 total. In those widths the largest exclusive costs were joint input projection (0.974 seconds), narrow input (0.917) and tiled expert gate (0.860). The prefill change leaves the verifier dispatch unchanged.

## Full requests

Two independent pairs ran in opposite orders for each workload with [the same executable](../benchmarks/v71-settings.csv). Only the fused-panel switch changed within a pair. The earlier qualified v57 values are historical references. The [completed sessions](../benchmarks/v71-trials.csv) include cold prefill from empty state, six fixed replies per process or all four coding turns per review.

| Metric | v57 | Four-chunk control | Fusion | Goal |
| --- | ---: | ---: | ---: | ---: |
| 150K fresh prefill, s | 155.853 | 130.198 | 130.743 | ≤100 |
| Review fresh prefill, s | 209.550 | 172.714 | 169.255 | ≤135 |
| Fixed, pooled tok/s | 316.322 | 313.917 | 314.213 | ≥316 |
| Slowest fixed reply, tok/s | 300.95 | 296.52 | 299.07 | ≥300 |
| Review, pooled tok/s | 186.734 | 191.695 | 192.203 | ≥300 |
| Follow-ups including waits, tok/s | 143.763 | 148.265 | 148.777 | ≥200 |

Model load and tokenization are part of setup. TTFT begins with the native request after setup. Process time includes startup and exit. Pooled rates use visible intervals divided by first-to-last seconds. Follow-ups include each first-token wait and all visible tokens.

| Completed process in order | Model s | Setup s | Tokenize ms | Prefill s | TTFT s | Process s | Pooled tok/s | Worst reply | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent71-cache-fused71 | 6.130 | 7.673 | 99.944 | 167.857 | 169.286 | 210.056 | 192.593 | 181.52 | 149.182 |
| agent69-cache-base71 | 5.845 | 7.348 | 115.385 | 172.342 | 173.768 | 214.298 | 191.707 | 181.24 | 148.213 |
| v71-base71r | 6.415 | 9.385 | 25.419 | 129.982 | 131.418 | 151.657 | 313.405 | 297.84 | — |
| v71-fused71 | 6.109 | 9.041 | 23.479 | 130.751 | 132.064 | 151.709 | 313.970 | 299.35 | — |
| v71-fused71b | 6.399 | 9.350 | 22.626 | 130.734 | 132.050 | 151.987 | 314.455 | 299.07 | — |
| v71-base71b | 6.058 | 8.987 | 23.416 | 130.414 | 131.728 | 151.218 | 314.431 | 296.52 | — |
| agent69-cache-base71b | 6.043 | 7.511 | 93.452 | 173.086 | 174.510 | 215.145 | 191.683 | 180.95 | 148.317 |
| agent71-cache-fused71b | 6.072 | 7.590 | 113.426 | 170.654 | 172.081 | 212.633 | 191.815 | 181.48 | 148.374 |

The review saved **4.485 and 2.432 seconds** of prefill and **4.242 and 2.512 seconds** of full session time. Fixed prefill grew by 0.769 and 0.320 seconds, with an average **0.410 seconds longer** process time. Fusion remains an experiment. The qualification and holdout suites stay reserved for a candidate that passes both workloads.

The [attempt log](../benchmarks/v71-attempts.csv) also contains a failed fixed control. After two complete replies, the verification graph check found only 597.69 MiB free. It stopped as required. We [retained the failure](../benchmarks/v71-exclusions.csv), checked both replies against the retry, then repeated the whole process with identical flags. No partial times enter the table. The lowest free VRAM at completed reply boundaries was 652 MiB for fixed, 768 MiB for control reviews and 770 MiB for fused reviews. The guard stayed at 640 MiB throughout.

The fused fixed replies ranged from 299.07 to 370.39 tok/s with a median of 311.29. Two of twelve missed 300, as did two controls. The eight review replies ranged from 181.48 to 205.23 with a median of 194.47. The slowest 64-interval windows were 222.06 and 120.85 tok/s respectively. [Review follow-ups](../benchmarks/v71-waits.csv) waited a median 1.730 s and a maximum 1.744 s for the first token.

All completed runs matched their archived prompt and response IDs, rendered bytes, EOS, seeds, stops, tool inputs where applicable, [verification widths](../benchmarks/v71-rounds.csv) and transfer counts. The earlier model's task outcomes therefore carry through. Every review still made 2,429 rounds with 3,012 proposals, 2,085 acceptances and 615 rollbacks. Fixed made 507 rounds with 1,944 proposals, 1,624 acceptances and 160 rollbacks. Expert and KV requests remained at 18.774 and 3.649 GB per review. These are logical request bytes. The [sampled PCIe link](../benchmarks/v71-hardware.csv) was Gen3 ×8.

## Clocks and interpretation

[Clock samples](../benchmarks/v71-clocks.csv) cover observed intervals inside prefill. We integrated the reported SM clock and board watts over those intervals with trapezoidal weights. This [sensitivity check](../benchmarks/v71-power.csv) leaves the raw wall times intact. Clock multiplied by time is neither an instruction count nor a replacement for the timer.

- Review mean clocks were 2.63% and 1.24% higher in the two fused runs. Their integrated SM clock totals fell by just 0.05% and 0.39%.
- Fixed clocks were 1.31% and 1.07% lower with fusion. Those clock totals fell by 0.57% and 1.03%.
- Across the eight starts, the [driver](../benchmarks/v71-clock-summary.csv) reported software thermal slowdown on 2,319 of 2,337 prefill polls, hardware thermal slowdown on one and idle on five. Peak reported core temperature was 79.16 °C. Mean GPU utilization exceeded 99.98% in each observed interval. This utilization reading says little about how often any particular instruction unit was busy. See the [Tensor Core study](TENSOR_RATE.md).

These differences are large enough to obscure an effect under a second. The results support lower expert-stage cost. They do not establish a reliable 3.46-second benefit attributable to fusion alone. No clocks or power settings changed.

## Would a second draft choice help?

The [offline replay](../tools/sibling71.py) uses recorded draft rankings, available confidences and the existing sampler preview. It starts a new history for each reply. After at least 16 rounds with fewer than 2.5 committed positions per round, it can spend a row on the first proposal's runner-up. Scheduling is decided before checking the target result at each position. No runtime tree, speculative KV branch or new sampler was enabled.

The control [reproduces all six width counts](../benchmarks/v71-sibling.csv), skips and accepted totals per reply for the 507 fixed and 2,429 review rounds. The [cost comparison](../benchmarks/v71-sibling-cost.csv) uses mean time per width separately for each turn and start. Width one includes cheap skipped drafts. The estimator charges 1.25 ms less for a skip, and adjusts the other width-one rounds so the measured total is unchanged. The table also prices the additional sibling at zero cost to illustrate the most optimistic case. Negative savings mean extra time.

| Review decision | Forks | Recovered | Rounds | Free extra row, ms saved | v71 width prices, ms saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Usual path | 0 | 0 | 2,429 | 0 | 0 |
| Always expand eligible pairs to width three | 784 | 105 | 2,362 | 625.77 | −590.96 |
| Only when the preview falls in the second probability interval | 22 | 2 | 2,427 | 13.23 | −21.01 |
| Replace the last candidate if its estimated yield is smaller | 2 | 1 | 2,429 | 0 | 0 |
| Also price an extra row against the marginal rate | 2 | 1 | 2,429 | 0 | 0 |

For always expanding, the break-even average cost of a new row was about 0.80 ms. The implied charge from these widths was 1.55 ms, before branch bookkeeping or recurrent-state isolation. Varying skip credit from 0 to 1.5 ms left the loss between 590.73 and 591.00 ms. The v69 timings also predicted a loss of 599.19 ms. Fixed had only five such expansions. A tree with different kernel costs could behave differently. This screen does not justify implementing one at today's prices.

The unchanged target alone averaged 20.575 seconds of verification on the fused review. Streaming 4,511 intervals at 300 tok/s allows 15.037 seconds for **all** generation. Removing all draft time at the current schedule would still miss the target. The next experiments need cheaper target rows or more useful commitments per round.
