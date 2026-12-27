# Wider Q8 reads and paired expert outputs

## Research question

The [latest Nsight Systems trace](FOUR_CHUNKS.md#grouped-q8-by-projection) attributed 49.52 seconds of GPU execution to three large Q8 shapes and 25.26 seconds to routed gate and up tiles. We studied two other engines for ways to reduce repeated loads in these kernels.

- [Basalt's Qwen GEMV](https://github.com/jesdga95/basalt/blob/9e5ad6817d3c177628e033903f3ef69456ddc59a/src/models/qwen4exp/kernels/s_gemv.cu#L171-L239) describes widening the code loads available to each lane. Its lane ownership and quantization differ from Qraft. The transferable idea is to place the next useful word beside the current one.
- [Basalt-Ampere's expert tile](https://github.com/dunkman/Basalt-Ampere/blob/b85f4f14af97dfcf785e31e774ff1ff39d11b51d/src/kernels/cuda/expert_tile.cuh#L228-L270) stages gate and up rows in the same work item. Keeping both in the same CTA or warp could improve panel reuse and reduce dispatch overhead.
- The [Ampere ring](https://github.com/dunkman/Basalt-Ampere/blob/b85f4f14af97dfcf785e31e774ff1ff39d11b51d/src/models/qwen4exp/kernels/dense_tc_ring.cuh#L21-L125) also suggests double buffering. Qraft already exercised this organization using 16-byte asynchronous copies, two 8 KiB buffers and FP32 arithmetic in [the shared-input study](EXPERT_WINDOWS.md#sharing-activations-across-q8-warps). The extra staging and barriers cost more than they saved. A further test needs a change in the amount of work shared.
- [Sharing attention data between verification queries](https://github.com/jesdga95/basalt/blob/9e5ad6817d3c177628e033903f3ef69456ddc59a/src/models/qwen4exp/kernels/qsa_dec_attn_body_verify.inc#L8-L13) requires compatible selections. On a sparse prefix, count identical ordered groups of blocks first. Preserve head order, position masks, page fills and reduction order.

These are original Qraft experiments. Both sources carry MIT licenses, [upstream](https://github.com/jesdga95/basalt/blob/9e5ad6817d3c177628e033903f3ef69456ddc59a/LICENSE) and [Ampere](https://github.com/dunkman/Basalt-Ampere/blob/b85f4f14af97dfcf785e31e774ff1ff39d11b51d/LICENSE). No code or pretrained data from either repository was imported. Their [3090 workload](https://github.com/dunkman/Basalt-Ampere/blob/b85f4f14af97dfcf785e31e774ff1ff39d11b51d/README.md#L15-L22) uses different quantization and context settings.

## Packed Q8

The [probe](../tests/pair_words.cuh) of the [paired kernel](../src/paired_prompt.cuh) places two adjacent 128-feature blocks' words in one 64-bit load per lane. The scales for those eight codes remain in the original order and can use one 128-bit load. A single lane still accumulates the features at its original offsets modulo 32. Each FP32 activation is multiplied by its original half scale before accumulation with the signed byte code. The XOR reduction and scatter use the production function.

Each [timing](../benchmarks/v70-words.csv) includes packing each input panel and evaluating the product across four weight addresses. The one-time weight permutation is outside these timings. An integrated test would have to include that conversion in setup, as well as a compatible decode path. The probe requires both weight layouts to compare them. Either layout by itself has the original size. The control uses the existing grouped Q8 dispatch. The check compares every output bit, the input panel boundary and output guards for 256 and 240 positions.

For each of four seeds, we compared forward and reverse order separately. Each comparison uses the median of five timings in that direction. Negative percentages mean lower time. The [summary](../benchmarks/v70-words-summary.csv) includes wins, ranges and the 240-position tail.

| Arm | Change | 2,048 → 12,288 | 2,048 → 8,192 | 4,096 → 2,048 |
| ---: | --- | ---: | ---: | ---: |
| 1 | Two adjacent groups loaded separately, original layout | −1.75% | −1.47% | +0.31% |
| 2 | Vector scales only | +0.69% | +1.03% | −0.31% |
| 3 | Paired codes only | −0.60% | −0.63% | +0.48% |
| 4 | Paired codes and vector scales | +0.92% | +1.22% | +0.41% |
| 5 | Arm 4, unroll one instead of two | +2.56% | +2.95% | +1.45% |
| 6 | Arm 5, budget four blocks per SM | −0.01% | +0.44% | +4.12% |
| 7 | Arm 4, budget four blocks per SM | +1.37% | +2.03% | +2.68% |
| 8 | Arm 4, bias conversion | +3.39% | +4.27% | +6.21% |
| 9 | Arm 5, bias conversion | +4.95% | +5.93% | +8.12% |

Arm 1 lowered the largest projection's 256-position median from 1,197.18 to 1,176.94 µs. All eight comparisons improved. The second projection won seven times, with one 2.16% regression. Both improved in all eight comparisons on the 240-position tail. The 4,096-input projection favored the baseline over arm 1 in six of eight comparisons. The arm 2 sample on this shape included a 56.68% slowdown. We retained all observations.

We selected **arm 1 for the two 2,048-input attention projections only** before the held-out comparison. There is no new weight conversion in that arm. Weighting its 256-position median changes by v69's measured projection times suggests about 0.62 s of possible savings, smaller than the earlier variation between review processes. This is a projection from isolated tests.

## Paired expert outputs

The [routed probe](../tests/joint_window.cuh) uses the same [four-chunk route lists](FOUR_CHUNKS.md) and 1,024 activations. It executes both projections, all short tails and both staging steps where required. It tests two projections per grid grouped by channel or interleaved between adjacent blocks. In a joint warp the register tile still has the original number of FP32 accumulators. Half the rows now use gate weights and half use up weights. Each writes to the original output slot so both intermediate tensors can be checked exactly before considering activation fusion. Short tails keep their control kernels.

Each format has 80 comparisons. There are two seeds, four layers, five starting positions and two orders, with six samples per arm and six executions per sample. The raw GGUF reference matches all 8,388,608 outputs per comparison. The [raw records](../benchmarks/v70-joint.csv) and [summary](../benchmarks/v70-joint-summary.csv) include all variants.

| Arm | 16 positions | Eight positions | Q4_K median change | Q5_K median change |
| ---: | --- | --- | ---: | ---: |
| 1 | Adjacent planes in one grid | Same | +0.87% | +3.81% |
| 2 | Interleaved blocks | Same | +0.71% | +3.09% |
| 3 | Same warp | Same | +2.47% | +3.22% |
| 4 | Same warp | Interleaved blocks | +2.55% | +2.49% |
| 5 | Interleaved blocks | v69 cooperative coefficients | −0.11% | +2.66% |
| 6 | Same warp | v69 cooperative coefficients | +1.57% | +2.20% |

Arm 3 improved only two of 80 Q4_K comparisons and one of 80 Q5_K comparisons. Arm 5 saved time in 48 of 80 Q4_K comparisons and zero of 80 Q5_K comparisons. Its changes affect two dispatch choices at once, so the table cannot attribute the entire difference to coefficient sharing. Keep the existing split outputs.

## Profiling and decision

[Nsight Compute](../benchmarks/v70-compute.csv) sampled one invocation per arm at the full 256-position projection shape and one group of 1,024 positions per expert format. The table excludes the input preparation, routing and scheduling kernels, which are timed in the full probes. The expert entries include all gate and up products including tails. Times from profiler replay are excluded from the performance comparisons.

| Product | Arm | DRAM read MB before → after | Warp instructions M before → after | Global store sectors M before → after |
| --- | ---: | ---: | ---: | ---: |
| 2,048 → 12,288 | 1 | 30.70 → 30.82 | 479.67 → 479.38 | 0.79 → 0.79 |
| 2,048 → 12,288 | 4 | 30.65 → 28.89 | 479.67 → 475.69 | 0.79 → 0.79 |
| Q4_K | 3 | 616.92 → 551.95 | 1,128.31 → 1,131.33 | 1.95 → 3.87 |
| Q5_K | 3 | 693.82 → 625.21 | 1,190.34 → 1,210.00 | 2.06 → 4.07 |
| Q4_K | 5 | 612.37 → 551.77 | 1,128.31 → 1,109.08 | 1.95 → 1.95 |
| Q5_K | 5 | 693.11 → 633.54 | 1,190.34 → 1,165.68 | 2.06 → 1.97 |

On the largest projection, arm 1 used the same 168 registers per thread. FMA activity in this sample rose from 70.46% to 71.78%. Arm 4 read less data but took longer in the unprofiled probe. The joint warp reduced DRAM reads but nearly doubled global store sectors when splitting the results. Fusing the final activation might avoid split stores. That requires checking the activated down panel and padded tails separately.

Compute Sanitizer memcheck returned no errors for the vector-load probe on the largest projection or the two joint-warp expert probes at offset 132,352. The [machine-code comparison](../benchmarks/v70-instructions.csv) checks both 64-bit halves of each SM 86 instruction with `cuobjdump`. All 16 existing grouped Q8 and routed tile specializations in the new build match the v69 executable. The selected projection matches the test binary across all 2,696 instructions. These checks complement the full request comparison.

## Independent six-turn comparison

We froze the switches before the first reply and ran one executable in the order A, B, C, C, B, A. Each process tokenized the same [79 pip source files](../benchmarks/v70-incident-files.csv) from empty state. The [wheel mirror case](../benchmarks/README.md#wheel-mirror-incident) opened with 195,806 tokens and ended at 197,716. The five tool results depended on the model's actual replies. No policy used this case for training, cost fitting or workload selection.

- **A** uses two-chunk groups and the original Q8 kernel.
- **B** uses [four chunks](FOUR_CHUNKS.md) and the original Q8 kernel.
- **C** uses four chunks and `--q8-pairs` for the two selected shapes.

[All timing and output records](../benchmarks/v70-incident.csv) are separate from the v69 qualification workloads. The two passes reverse the comparison order. Setup includes model load and tokenization. TTFT starts after setup and includes fresh prefill, the switch to generation and the first visible token. Process time covers all six turns from process launch through exit.

| Order | Model s | Setup s | Tokenize ms | Prefill s | TTFT s | Process s | Stream tok/s | Follow-ups tok/s | Median prefill MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 6.197 | 7.728 | 148.354 | 174.691 | 176.120 | 195.931 | 222.367 | 164.287 | 1365.0 |
| B1 | 5.900 | 7.466 | 151.170 | 173.762 | 175.188 | 194.737 | 222.609 | 164.669 | 1335.0 |
| C1 | 5.921 | 7.482 | 157.227 | 175.318 | 176.739 | 196.725 | 221.761 | 164.321 | 1305.0 |
| C2 | 6.242 | 7.839 | 136.206 | 175.711 | 177.135 | 197.206 | 222.586 | 164.651 | 1305.0 |
| B2 | 6.059 | 7.626 | 157.111 | 175.948 | 177.382 | 197.104 | 221.831 | 164.219 | 1305.0 |
| A2 | 6.038 | 7.613 | 142.041 | 180.601 | 182.035 | 201.902 | 222.607 | 164.617 | 1305.0 |

| Arm | Mean prefill s | Mean TTFT s | Mean process s | Pooled tok/s | Slowest tok/s | Follow-ups tok/s | Median warm TTFT ms | Worst warm TTFT ms | Minimum free MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 177.646 | 179.078 | 198.916 | 222.487 | 154.249 | 164.452 | 309.794 | 711.002 | 691.816 |
| B | 174.855 | 176.285 | 195.920 | 222.219 | 154.704 | 164.444 | 309.688 | 710.193 | 720.000 |
| C | 175.514 | 176.937 | 196.965 | 222.173 | 154.361 | 164.486 | 308.295 | 709.520 | 720.000 |

Four chunks reduced prefill by 0.93 and 4.65 seconds against two chunks. The mean process gain was 3.00 seconds. CPU preparation, clocks and actual generation also varied between runs, so the range is important. The candidate streamed 0.27 tok/s slower on average.

The change from B to C **added 1.56 seconds** of prefill in the first pass and **saved 0.24 seconds** in the second. Both full processes with paired reads were slower by 1.99 and 0.10 seconds. On average C added 0.66 s of prefill and 1.04 s of wall time. An isolated 1.75% kernel gain did not yield a repeatable application gain. Keep `--q8-pairs` off. Neither experimental path qualifies as a replacement for v57.

The [prefill checkpoints](../benchmarks/v70-incident-chunks.csv) cover all 195,806 positions. The two-chunk sweep lengths were 269, 254, 176 and 65 chunks. With four chunks they were 269, 251, 175 and 69, including 7,182 grouped FFN launches across layers. Each process evaluated 222 more positions after the sweeps. The explicit sweep counters agree at 60 transfers and 29.192 GB per process. The [hardware records](../benchmarks/v70-incident-hardware.csv) include host and device memory peaks, link speed, CPU use and clocks. Available physical RAM stayed above 64 GiB and median prefill GPU utilization was 100% on every start.

All six replays produced the same 1,191 visible tokens. [Width records](../benchmarks/v70-incident-rounds.csv) show 433 rounds, 757 acceptances from 1,056 proposals, 12 draft skips and 143 rollbacks per process. There were 3,710 expert misses requiring 7.767 GB and 241,168 KV pages requiring 1.976 GB. The 29-token trace request ended after six rounds. That makes its streaming rate more sensitive to one slow round than the longer responses.

### Output quality

We ran the [archived v57 executable](../benchmarks/v70-reference.csv) separately on the identical opening, original v57 settings, six-turn limits and seeds. Its results do not enter the timing pairs. The [reference audit](../tools/reference70.py) confirms the same generated IDs, answers, tool feedback, occupied lengths, stops and task scores for all six responses. Its prefill took 216.185 s in one unpaired start. It used 432 rounds, 758 acceptances from 1,069 proposals and 149 rollbacks. The later schedule committed identical outputs in 433 rounds with 143 rollbacks. We ran this replay solely to check output parity. The offline regression scripts ran during part of this replay.

The engine generated six replies. The automated checker accepted the trace request and the required terms in the handoff, **two of six checks**. Manual review found that the final answer stopped at its 768-token cap just as it began listing the tie breaks. The keyword check therefore overstates completion.

| Turn | Automated check | Manual review |
| --- | --- | --- |
| Request a trace | Pass | Correct class, filter and comparison key. |
| Edit two files | Fail | Selected the right functions but included `return` in both replacements. The requested spans were only the expressions following `return`. |
| Stable artifacts | Fail | Omitted the distinct project `cloudio` and selected `1.12` ahead of `1.12.post1`. |
| Exact pins | Fail | Missed the parsed equality of `1.09` and `1.9`. |
| Resync | Fail | Handled the new non-yanked ties, but kept the same pin error and included prose before the JSON. |
| Handoff terms | Pass | Identified the bugs and both replacements. The pinned policy explanation was internally inconsistent, and the answer ended before the tie break and regression checks were complete. |

The scoring adapter stayed fixed. No prompt or grading edits were made in response to these answers. This incident tests the ability to follow a tool contract and reason over a long history. Matched outputs show the effect of the optimizations on this behavior. They cannot establish general coding quality.
