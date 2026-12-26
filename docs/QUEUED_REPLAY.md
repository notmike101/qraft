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
