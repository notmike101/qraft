# Two recurrent state rows per group

[Targets](PERFORMANCE_GOAL.md) · [Measurement guide](../benchmarks/README.md#v66-recurrent-prefill) · [Prior experiment](EXPERT_WINDOWS.md) · [Backlog](OPTIMIZATION_ROADMAP.md)

**Grouping recurrent state updates cut average fresh prefill by 2.44 seconds at 150K and 4.38 seconds at 192,574 tokens.** Every paired run also finished sooner. Agent generation changed little. Fixed generation slipped 0.46% against the control. Neither arm passed both fixed-speed gates.

## What changed

The [v65 standalone result](EXPERT_WINDOWS.md#sharing-recurrent-inputs-without-reordering-time) suggested that grouping adjacent state rows could save about five seconds on the review. [This engine build](https://github.com/notmike101/qraft/commit/c9116e95565c83f755e8adee4305809d0bbc61f6) tests that prediction with one opt-in switch, `--group-delta`. Qraft still uses all 40 backbone blocks, the existing GGUF weights, tokenizer, DFlash2 draft and full target sampler.

The original update gives each 128-component state row a warp. Each lane keeps four components and accumulates its four terms in order. A warp then reduces the partial sums in XOR strides 16, 8, 4, 2 and 1. The update runs in token order because each step needs the state produced by its predecessor.

The [new kernel](../src/delta_group.cuh) gives two adjacent rows to a half warp. A lane now holds the original partial sums for lanes 16 apart, still accumulated separately. It adds that pair locally, then executes XOR strides 8, 4, 2 and 1. Both rows use the same head's query, key, beta and decay coefficients. Four successive iterations are unrolled, preserving the data dependence through every step. The grid shrinks from 1,024 to 256 blocks of 128 threads. No state or weight precision changes.

Only prompt work on 256 or 240 positions without an active speculative journal can use this path. Other sizes, journal replay, rotated state banks, convolution, sparse selection, tool ingestion and token verification retain their previous dispatch. Two-chunk expert grouping does not combine the two recurrent steps. The kernel takes no additional persistent allocation. The previous setting is available by dropping `--group-delta`.

## Matched fresh processes

Both arms use the same executable with the [two-chunk configuration](EXPERT_WINDOWS.md), including demand-based expert retention. Only the candidate requests grouped recurrence. The v57 figures are historical, and the same-build column isolates the effect of this switch. The paired processes ran in opposite orders on a single RTX 3090. No profiling or recording of future tokens contributes to these rates.

| Metric | v57 | Same-build control | Grouped | Target |
| --- | ---: | ---: | ---: | ---: |
| 150K prefill | 155.853 s | 135.580 s | 133.136 s | 100 s |
| 192,574 prefill | 209.550 s | 182.484 s | 178.100 s | 135 s |
| Agent generation | 186.734 | 191.492 | 191.921 | 300 tok/s |
| Agent follow-ups including waits | 143.763 | 148.093 | 148.289 | 200 tok/s |
| Fixed generation | 316.322 | 314.842 | 313.390 | 316 tok/s |
| Slowest fixed reply | 300.950 | 298.417 | 298.878 | 300 tok/s |

The fixed exercise evaluates exactly 150,000 inputs before the first reply, reserves 512 more and reuses its own prefix only for the five subsequent replies. The coding exercise evaluates all 192,574 inputs and reaches 199,194 tokens after the four replies and three tool results. [Process order](../benchmarks/v66-attempts.csv) and [requests](../benchmarks/v66-trials.csv) include every start. Setup includes initial tokenization and model load. The fresh request clock for TTFT starts after setup. On follow-ups the request clock includes reading and tokenizing tool feedback. Full process time includes setup and exit. Overlapping times must not be added.

| Process in order | Model s | Setup s | Tokenize ms | Prefill s | TTFT s | Process s | Pooled tok/s | Worst turn | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 150K control A | 6.169 | 9.202 | 32.459 | 134.276 | 135.588 | 155.330 | 316.163 | 299.948 | — |
| 150K grouped A | 6.179 | 9.100 | 24.966 | 131.769 | 133.086 | 152.813 | 314.890 | 299.344 | — |
| Review grouped A | 5.883 | 7.331 | 98.446 | 175.672 | 177.108 | 217.696 | 192.455 | 181.729 | 148.830 |
| Review control A | 6.158 | 7.663 | 99.788 | 181.174 | 182.605 | 223.517 | 191.532 | 181.282 | 148.109 |
| Review control B | 5.854 | 7.372 | 96.909 | 183.794 | 185.237 | 225.990 | 191.452 | 180.803 | 148.077 |
| Review grouped B | 6.058 | 7.546 | 97.300 | 180.527 | 181.965 | 222.567 | 191.389 | 180.562 | 147.752 |
| 150K grouped B | 6.315 | 9.403 | 23.790 | 134.502 | 135.819 | 155.863 | 311.904 | 298.878 | — |
| 150K control B | 6.238 | 9.113 | 24.356 | 136.883 | 138.197 | 157.827 | 313.531 | 298.417 | — |

The 150K opening saved 2.51 and 2.38 seconds. The review saved 5.50 and 3.27 seconds. Across the pairs, average full-process time fell from 156.58 to 154.34 seconds and 224.75 to 220.13 seconds respectively. Mean process throughput rose from 13.61 to 13.81 and from 20.09 to 20.51 visible tokens per second, including the wait for the fresh prompt. With only two pairs per workload we cannot infer a stable change in streaming speed.

| Grouped replies | Min / median / max tok/s | Worst 64 intervals tok/s | Per-reply p50 gap ms | Per-reply p95 gap ms | Warm TTFT range ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 150K | 298.88 / 310.68 / 365.66 | 222.33 | 0.002–0.008 | 17.14–18.44 | 0.321–0.369 |
| Review | 180.56 / 193.68 / 205.16 | 120.60 | 6.18–6.55 | 13.74–14.68 | 1,532–1,772 |

Seed 17 fell below 300 tok/s in both 150K starts in each arm. The grouped path needed to save another 56 ms per six-reply stream to reach the pooled threshold and 6.03 ms on the worst reply to reach its own floor. Each fixed process accepted 1,624 of 1,944 draft tokens over 507 rounds with 160 rollbacks. Each review accepted 2,085 of 3,012 over 2,429 rounds with 615 rollbacks and 504 skipped drafts. There were no fallbacks. Generated token IDs, rendered bytes, EOS, seeds, tool feedback and task checks matched. This confirms parity on these cases, including the same limitations in answer quality.

Streaming pools first-to-last visible intervals over their elapsed time across replies. Follow-ups count 2,979 visible tokens over all three complete requests, including [input waits](../benchmarks/v66-waits.csv). The raw [width table](../benchmarks/v66-rounds.csv) separates target evaluation from complete rounds. [The accepted prefix and width choices](EXPERT_WINDOWS.md#why-coding-agent-generation-is-slower) are unchanged by this switch.

[Hardware samples](../benchmarks/v66-hardware.csv) showed PCIe 3.0 ×8 during all phases. Both grouped review prefills reached 100% median GPU activity at 1,290–1,335 MHz and 294–300 W. The process used about 0.145 CPU cores during prefill and about one during the first reply. Median PCIe RX was 15,649–16,235 KiB/s in prefill versus 1.09–1.22 million KiB/s in the first reply. Samples can miss short bursts. Each review requested 18.774 GB across 8,972 expert misses and 3.649 GB across 445,474 KV misses, identical to the control. Each fixed run requested 1.744 GB of expert data and 0.517 GB of KV.

Reply checks recorded at least 664 MiB free on the fixed runs and 784 MiB on the review. Sampled whole-device use peaked at 23,338 and 23,218 MiB respectively. WDDM dedicated memory peaked at 22.40 GiB and shared at 23.04 GiB. The largest process working set was 48.81 GiB. Available host memory stayed above 66 GiB.

## Real sparse and recurrent work

These are separate, instrumented [Nsight Systems sweeps](../benchmarks/v66-sweeps.csv), covering 751 chunks of 256 positions, including all 22,530 recurrent launches. Both diagnostics recorded the ranked routing IDs and target sampler decisions. The remaining 318 input tokens are included in total prefill, outside these sweep ranges.

| Start token | Previous recurrence | Grouped recurrence | Previous sweep | New sweep |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3.976 s | 2.181 s | 60.979 s | 60.027 s |
| 68,864 | 3.736 s | 2.041 s | 58.253 s | 57.173 s |
| 132,352 | 2.581 s | 1.410 s | 41.246 s | 40.482 s |
| 176,128 | 0.954 s | 0.521 s | 15.461 s | 15.188 s |
| Total | 11.248 s | 6.153 s | 175.939 s | 172.871 s |

The update itself took **45.3% less time**. Total sweep time fell by 3.07 seconds. The [other launch shapes](../benchmarks/v66-shapes.csv) and call counts matched across traces, but durations varied. The grouped Q8 products rose from 71.57 to 72.59 summed seconds, and the two routed expert kernels rose from 52.70 to 53.37. A comparison of single profiles cannot attribute these differences to the recurrent switch. Unprofiled full requests determine whether to keep it.

The kernel union fell from 174.107 to 171.024 s. Explicit host-to-device copies transferred 29.636 GB and took 4.605 s, with just 0.740 s outside kernels. Device-to-device copies moved 183.052 GB. CPU input gathering took 0.378 s. These measures distinguish demand, transfer time, overlap and latency. They say little about the cost of a miss during verification.

The [ranked route log](../benchmarks/v66-checks.csv) matched all 61,623,680 expert IDs in the v65 capture, including their per-token ranks. The [draw log](../benchmarks/v66-audit.csv) matched byte for byte over 4,515 visible tokens. [All 2,429 verification rounds](../benchmarks/v66-targets.csv) retained their width and node counts. [Every verification width](../benchmarks/v66-verification.csv) still used the original state bank update. The isolated [word comparisons](EXPERT_WINDOWS.md#sharing-recurrent-inputs-without-reordering-time) cover synthetic activations and carried states at four chunk boundaries. The integrated review checks routes, sampler observations, continuations and rollback behavior. It does not dump every intermediate state tensor.

## Can eight heads share a sparse KV block?

The v66 trace spent 12.720 s on sparse attention tiles during prefill. During verification the same kernel accounted for 0.425 s of exclusive time, including 0.239 s at widths one and two. The full-prompt opportunity is larger.

The prior [four-head path](../src/attention_tile.cuh) uses two blocks to read the same selected keys and values across eight heads. The [new standalone kernel](../tests/full_heads.cuh) uses one block. Each warp processes two sets of four rows. One warp per head computes both halves of the softmax and adds the two warp sums in order. Every thread accumulates a value component over all 64 selected positions. We tested twelve combinations of unrolling, vector storage of probabilities and processing one or two selected four-row blocks at a time. All use the same key dot-product order, FP32 accumulation and original FP16 KV.

The [test](../tests/full_heads.cu) compares the 32 complete 64-position splits, leaving split 33 and a guard untouched. It uses a 192,574-row address space, synthetic queries, repeated random KV data and changing selected blocks. In the scattered case each position samples 512 distinct blocks. In the other case 256 blocks are shared recent history and the rest are sampled. All **6,480,101,376** compared FP32 words and the guards matched. Early context and the last partial split still need integration checks.

| Positions | Scattered time saved | Half shared time saved |
| ---: | ---: | ---: |
| 256 | 6.43% | 26.51% |
| 240 | 6.54% | 26.35% |
| 1 | 14.05% | 13.23% |
| 2 | 13.97% | 20.40% |
| 4 | 8.35% | 16.04% |
| 8 | 5.90% | 16.97% |

The table shows arm 10, which considers two four-row blocks together, unrolls all 16 value groups and stores probabilities by head. It won all 96 seed, shape and order comparisons. Arm 6 was faster on scattered long batches but slower on the shared case and at width one. The [4,992 measurements](../benchmarks/v66-heads.csv) cover four processes, eight alternating passes and 13 implementations. Each CUDA graph replays the same input 3 times at long lengths or 96 at short widths. The [paired changes](../benchmarks/v66-heads-summary.csv) compare order-specific medians. These warm repeats favor locality, especially at small widths.

At 256 scattered positions [Nsight Compute](../benchmarks/v66-heads-compute.csv) recorded 105.64 to 69.47 million global load sectors and 71.14 to 38.17 million L2 read sectors for arm 10. DRAM reads rose slightly, from 1.071 to 1.087 GB. The long scoreboard stall share grew from 19.52% to 45.76%. The gain varies with address reuse, so measure real selections in context. **None of the v66 verifier timings use the eight-head kernel.**

## Decision

Keep the grouped update in the experimental stack. Review prefill is 15.0% lower than historical v57 but still 43.10 seconds above the target. Agent streaming used 23.505 seconds. Target evaluation alone took 20.614 seconds, already 5.58 seconds over the entire streaming budget. The next test shares the KV reads in a complete request, including sparse selection boundaries and the last partial split. Retain v57 and v4-slim. No serving process or near-capacity qualification was part of this test.
