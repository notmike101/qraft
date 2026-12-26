# When can the next draft start?

[Performance history](PERFORMANCE.md) · [Source](../tests/spec150.cu) · [Eight restored runs](../benchmarks/v50-saved.csv) · [Offline check](../tools/check50.py)

Warpwren v50 changes how two steps run after a proposal. The verifier can queue a rollback without waiting on the host before the next draft. The CPU also scores four DFlash2 candidates together. Both changes are optional. The [v49 pricing rule](VERIFY_COSTS.md), 24,576 draft rows, 248,320 target rows, sampling and expert residency policy are unchanged. A separate [CUDA gate experiment](LANE_SCALES.md) was slower and stays in the test suite.

## Ordering after a rejection

A rejected proposal leaves a valid prefix of the target batch. For example, if the first proposal in a batch of eight fails, the pending token still belongs in the context. The engine replays one position from its journal to recover the correct state. The other seven positions must never become visible to the next decode.

1. The target graph completes before the CPU reads its candidate list and samples the reply. Only the target sampler can emit a token.
2. For a partial batch, the target stream restores the convolution and index state and recomputes the committed part of DeltaNet. This work reads saved projections, the existing device token buffer and the previous bank selector.
3. A separate stream publishes the accepted feature taps and runs the next draft. The draft reads a committed prefix of immutable features. It has its own input, output and scratch buffers for these operations.
4. With `--queue-replay`, the host can submit that draft without first synchronizing the target stream. The next target run writes its bank selector and transfers staged token data on the same stream as the replay. CUDA orders those writes after the replay. The next host read still waits for the complete target run.
5. The last round, EOS and short tails still drain pending rollback explicitly. The switch requires staged graph verification, overlapping replay and queued draft publication. It excludes the draft bypass mode.

### Stress test for the stream dependency

The [block test](../tests/block.cu) starts with each of the two DeltaNet buffers active and exercises every commitment length at widths 2, 3, 4, 6 and 8, plus one-position decoding. It forces all routes to miss before processing the speculative batch. One variant checks state after a synchronized rollback. The queued variant immediately stages a divergent token and submits another target graph on the same stream, with no CPU wait between the two operations. It checks the resulting state *after* that extra token. A clean sequence of single-position evaluations supplies the reference in both cases.

[Both modes](../benchmarks/v50-rollback.txt) passed 58 cases each. Each compared 66,181,120 state bytes per case, 14,402,560 divergent logits in total and 179,796 expert planes across 59,932 forced loads. Minimum free VRAM in the queued test was 666 MiB.

Build `blockcost` and run `blockcost.exe --mix-rows-rollback` and `blockcost.exe --queue-replay-rollback` against the local prefix. This test stresses target ordering without a draft to hide a race. The full 150K runs additionally exercise live proposal graphs on the other stream.

## CPU candidate scores

The [SSE2 selector](../src/selector.h) widens BF16 codebook entries by placing their bits in the upper half of an FP32 word. It forms 256 products of the predecessor row and hidden vector once for each draft position. Four matching successor values enter one SIMD register. A lane owns one candidate from start to finish. It adds its 256 products to its original logit in the scalar order. No horizontal reduction or change to tie handling is needed. The next position still depends on the winning token.

A model-free test covered 65,536 scores with unaligned inputs, mixed signs, shuffled IDs and repeated rows. On a restored 150K prefix, `--check-selector --check-list --queue-replay` compared all 58,016 live draft scores and 4,725,840 target candidates byte for byte. The comparison switches were off for timings.

## Restored prefix

One binary ran in the order shown, then in reverse order. All eight processes emitted 2,131 visible IDs across six replies and ended at EOS. Each process made 518 rounds, proposed 1,918 tokens and accepted 1,613. Verification widths, rollbacks, 855 expert fills and 95,864 KV page requests matched the saved v49 control.

| Configuration | First order tok/s | Reverse order tok/s | Pooled tok/s | Draft + commit ms/round | Target ms/round |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 309.08 | 308.52 | 308.80 | 1.5730 | 11.6421 |
| Queue replay | 308.94 | 309.00 | 308.97 | 1.5343 | 11.6660 |
| SIMD scoring | 308.97 | 308.98 | 308.98 | 1.5514 | 11.6555 |
| Both | 310.07 | 310.25 | 310.16 | 1.4988 | 11.6608 |

Counting just the last CPU wait would overstate the gain. With both switches, the commit bucket fell from 0.186 to 0.043 ms, while draft time rose from 1.387 to 1.456 ms. The two together saved about 74 µs per round. Target time rose by 19 µs. The combined setting improved pooled generation by **0.44%**. Either change alone was within the spread between the controls. Late GPU samples also varied between 1,680 and 1,710 MHz. The restored results exclude a full prefill and the slowest combined reply reached 284.20 tok/s.

Recalculate these tables with `python tools/check50.py`. The local log audit uses `python tools/check50.py saved`. It checks the binary hashes, width schedule, all sampled IDs, rendered bytes, stops, expert fills, KV requests and headroom before writing the public CSV.

## What the profiler saw

Two Nsight Systems [captures](../benchmarks/v50-overlap.csv) of the same binary verified widths 3, 8, 4 and 1 on a restored prefix. Each recorded 4,569 kernels. The width-eight batch rejected its first proposal. Its replay ran 31 convolutions, 30 preparation kernels, 30 DeltaNet updates and 10 index pooling kernels on the target stream. The [analysis](../tools/trace50.py) merges intersecting intervals before measuring time.

| After the width-eight batch | Control | Both options |
| --- | ---: | ---: |
| GPU time in replay kernels | 386.08 µs | 381.89 µs |
| Concurrent with accepted feature publication | 203.62 µs | 197.82 µs |
| Concurrent with the next draft network | 0 µs | 0 µs |
| End of replay to next draft embedding | 422.88 µs | 84.54 µs |
| End of replay to next target expansion | 4.17 ms | 3.42 ms |

The new schedule allows earlier submission. In this pair of captures only feature publication overlapped rollback. The next embedding started sooner after the replay finished. Per-node graph tracing can [inflate host submission time](PERFORMANCE.md#how-much-of-a-graph-launch-is-tracing-overhead), so the gap reduction is specific to this profiled rejection. In the candidate capture, expert products occupied 26.82% of summed kernel time, other matrix products 19.96%, residual mixing 12.42% and drafting 10.75%.

## Two fresh starts

The [fixed arguments](../benchmarks/v50-args.json) add only `--queue-replay` and `--lane-selector` to v49. Each unprofiled process evaluated all 150,000 input tokens and ran one initial request and five prefix hits with 512 output positions reserved. All 4,262 visible IDs, rendered bytes and twelve EOS stops matched the frozen v4-slim answers. Each start used the same six schedules as v49. Seed 17 still failed an assertion in its own generated code. The fractional-input probes still failed on seeds 17, 19 and 20.

| Metric | Start A | Start B |
| --- | ---: | ---: |
| Load | 8.97 s | 8.94 s |
| Fresh prefill | 154.52 s | 156.86 s |
| First token excluding load | 155.81 s | 158.15 s |
| Median first token on five hits | 0.422 ms | 0.398 ms |
| Pooled generation | 304.91 tok/s | 304.01 tok/s |
| Prefix hits only | 309.93 tok/s | 308.99 tok/s |
| Minimum free VRAM at reply boundaries | 692 MiB | 692 MiB |

Across both starts, generation took 13.959 seconds for 4,250 visible intervals. **304.458 tok/s** is 99.42% above v4-slim and 1.05% above v49. Counting first-token waits gives 2.40 tok/s for the two initial requests and 13.00 tok/s for all twelve. [Mean prefill](../benchmarks/v50-prefill.csv) fell by 0.44 seconds, well within the spread of these two starts. The prompt execution path was unchanged. A CPU build of the separate rollback test ran during part of start A's prefill. No other GPU workload from this experiment ran alongside qualification.

The [host samples](../benchmarks/v50-host.txt) show 100% median GPU utilization during prefill and 98% during generation. Generation used about 0.95 logical CPU cores on average. Median SM clocks were 1,672.5 and 1,635 MHz during generation. WDDM sampled 22.372 GiB peak dedicated and 23.031 GiB peak shared memory in each process. Sampled receive rates during generation had medians of 394 and 376 MiB/s on PCIe Gen3 ×8. The engine requested 1.729 GB of expert weights and 0.785 GB of KV pages per start, exactly as in v49. These counts describe requested data, separate from device-wide PCIe samples.

## Remaining time by seed

| Seed | v49 pooled tok/s | v50 A | v50 B | v50 pooled tok/s | Mean ms/round | Budget at 300 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 278.64 | 283.73 | 283.00 | 283.37 | 14.229 | 13.440 |
| 17 | 283.37 | 287.62 | 285.40 | 286.51 | 12.649 | 12.080 |
| 18 | 314.93 | 318.04 | 318.57 | 318.31 | 13.333 | 14.146 |
| 19 | 307.64 | 310.22 | 309.24 | 309.73 | 13.242 | 13.671 |
| 20 | 294.15 | 296.34 | 296.94 | 296.64 | 13.634 | 13.481 |
| 21 | 368.71 | 372.09 | 369.25 | 370.66 | 14.515 | 17.933 |

Only six streams met 300 tok/s. At the same output lengths the pooled target requires another 40.84 ms across both starts. Reaching 300 on each of the six slower replies requires 327.15 ms across those replies. At unchanged round counts, a uniform reduction of 6.51% in [target verification](../benchmarks/v50-seed-widths.csv) would cover both goals. A change limited to width eight would need 16.35%. Use `python tools/width48.py --v50` for the per-reply budgets.

The [phase totals](../benchmarks/v50-cost.txt) put average draft plus commit time at 1.526 ms per round, down from 1.609 ms. Target verification fell from 11.929 to 11.876 ms, though its kernels were unchanged. The clocks and the additional target variation help explain why the fresh comparison shows a larger improvement than the restored controls. Phase durations include EOS work, while the visible interval ends at the last visible token.

## Reproduction

Build `spec150` and `selector_test` as described in [the project guide](../AGENTS.md#development-commands). Run the [fixed experiment](../benchmarks/README.md#fixed-150k-experiment) with the v50 arguments. Remove both new flags for a same-binary control. The original [v4-slim arguments](../benchmarks/v4-args.json) remain available for the frozen comparison.

The summary commands use public CSVs. The last two commands require the original local prefix runs and an installed Nsight Systems. Choose unused labels for new captures.

```powershell
python tools/check50.py
python tools/width48.py --v50
python tools/trace50.py
.\tools\profile19.ps1 -Arm v50-base -Label v50-base-trace -DraftRows 24576
.\tools\profile19.ps1 -Arm v50-both -Label v50-both-trace -DraftRows 24576
```

With the original local logs, `python tools/check50.py fixed` checks both starts against v49. Run `python tools/trace50.py export` to verify the capture and binary identities, check the 101 replay kernels and regenerate the overlap table.

## Four-turn coding investigation

The [frozen session](../benchmarks/sessions.csv) examined expert caching in 74 files. The opening prompt contained 192,574 tokens and the fourth turn ended at 199,194. The same 4,515 output IDs, bytes, stop conditions and tool feedback matched v49. The first turn still reached the 1,536-token cap and included a calculation error.

| Measurement | v49 | v50 |
| --- | ---: | ---: |
| Fresh prefill | 210.29 s | 209.37 s |
| Generation across four turns | 181.63 tok/s | 182.77 tok/s |
| Three follow-ups including first-token waits | 140.41 tok/s | 141.13 tok/s |
| Full process with startup and prefill | 17.74 tok/s | 17.88 tok/s |
| Slowest window over 64 intervals | 106.99 tok/s | 106.52 tok/s |
| Longest inter-token gap | 55.39 ms | 57.70 ms |

The v50 process took 252.47 seconds. Minimum free memory at turn boundaries was 812 MiB. All four generation rates rose slightly, but the slowest window and longest pause got worse. The [width table](../benchmarks/v50-session-widths.csv) accounts for 2,420 rounds. Of those, 1,694 verified one or two positions. Generation averaged 1.86 visible intervals per round, versus 4.10 at 150K. The session requested 22.33 GB of expert weights and 3.45 GB of KV pages on both versions. This pair measures the same agent inputs and replies. It cannot separate the effects of different context lengths, text and acceptance rates on the gap relative to the fixed prompt.

Run `python tools/pace_report.py --v50` for the [interval comparison](../benchmarks/v50-pacing.csv). For a new session, add `-QueueReplay -LaneSelector` to the v49 PowerShell agent command and choose a new tag. Use `python tools/check50.py agent` for the original local run.

## How much delay tracks expert transfers?

The [round table](../benchmarks/v50-demand.csv) pairs an independent diagnostic route capture with the visible timestamps of the two unprofiled starts. The diagnostic used a saved prompt, so it had different expert capacity. The [replay](../tools/demand50.py) first checks those cache misses by layer, then recalculates placement using the actual fresh budget of 8,939 slots. On both starts, the replay matches all six measured expert counts and byte totals. It also verifies that the observed pauses over 1 ms line up with every proposal round. That timing threshold is specific to these recordings. No diagnostic routes, token matches or timings enter the running engine.

| Seed | Expert requests | Absent at startup and never previously requested | Other fills | Time to save per stream |
| --- | ---: | ---: | ---: | ---: |
| 16 | 796.35 MB | 634.26 MB | 162.10 MB | 72.44–75.88 ms |
| 17 | 369.12 MB | 211.25 MB | 157.88 MB | 69.17–82.17 ms |
| 20 | 225.62 MB | 86.43 MB | 139.18 MB | 12.50–15.00 ms |

The first appearance of an absent expert requires a fetch under any demand-only policy with the same starting slots. Across all six replies those first accesses total 1,079.34 MB per process. Reducing the number of protected experts from 96 to 16 or zero left all 819 misses unchanged. An offline [eviction comparison](../benchmarks/v50-eviction.csv) with advance knowledge of every future access still fetched 1,083.94 MB with 96 protected slots. That hypothetical policy helps estimate the remaining opportunity. The live engine cannot know future routes.

To estimate the relation to visible pauses, the analysis fits each start separately. It omits the first use of each width and each rollback length to reduce graph creation effects, retaining 507 of 518 rounds. The response is the gap before the next burst of visible tokens. Predictors are a separate intercept per seed and width, the previous replay length as a category, the number of distinct layer and expert pairs and MB requested from the expert cache's backing store.

| Fit | Start A | Start B |
| --- | ---: | ---: |
| Additional gap per MB of requested experts | 134.23 µs | 133.71 µs |
| Root mean squared error with bytes | 0.176 ms | 0.179 ms |
| Root mean squared error without bytes | 0.542 ms | 0.541 ms |

These coefficients describe associations on the recorded schedule. They include any correlated work, such as cold gate execution, and cannot establish bus bandwidth or guarantee a speedup. For seed 17, the fit associates about **49 ms** with all expert transfers, below the 69–82 ms that reply needs. The 158 MB of [weights evicted before their first use](PAGE_BUDGET.md#expert-cache-misses) corresponds to about 21 ms. For seed 16, most of the transfer volume comes from initial placement. This makes initial coverage and concurrent transfers worth testing alongside faster matrix products. Changing the eviction rule alone has limited room.

Use `python tools/demand50.py` with NumPy to reproduce the fit. The original diagnostic added `--audit-experts results/v50-routes.bin --audit-draws results/v50-draw.csv` to the saved-prefix candidate. The raw capture stays local. The public tables contain no token text or expert IDs.
