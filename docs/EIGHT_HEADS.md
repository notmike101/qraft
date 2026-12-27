# Sharing sparse attention reads across eight heads

[Workload and gates](PERFORMANCE_GOAL.md) · [Replay guide](../benchmarks/README.md#v67-eight-head-sparse-attention) · [Four-head control](RECURRENT_PREFILL.md) · [Next experiments](OPTIMIZATION_ROADMAP.md)

**The eight-head path saved half a second on 150K and gave no repeatable improvement on the four-turn review.** The first review took 2.46 seconds longer and the second finished 2.51 seconds sooner. All completed continuations matched. The new flag stays off.

## What the engine executes

In the [v66 trace](RECURRENT_PREFILL.md#can-eight-heads-share-a-sparse-kv-block), sparse attention tiles consumed 12.72 seconds during the full prompt sweeps and 0.425 seconds of exclusive GPU time during target verification. Qraft uses 16 query heads per sparse layer. Eight heads share a single KV head. Two adjacent groups of four heads were loading identical data. We expected that one group of eight could reduce duplicate reads and save around 0.8 to 3.3 seconds of review prefill if the standalone gains carried over.

The [experimental build](https://github.com/notmike101/qraft/commit/6b1f7241f4e2f6f9960872a440dd537618d5397c) adds `--eight-heads` alongside `--fast-attn` in `spec150`. For each of the 32 complete splits of 64 selected positions, [one CUDA block](../src/eight_heads.cuh) covers eight heads. Each warp computes key dot products for eight positions and then computes softmax statistics for one head. Each thread accumulates one output component for all eight heads in position order. All 256 threads reach the same barriers. Each warp reduces the two halves of its 64 probabilities separately before adding the two sums. Queries and partial sums remain FP32. KV storage remains FP16.

The [dispatcher](../src/attention_tile.cuh) keeps dense addressing through 2,051 occupied positions. At 2,052 the model selects 512 complete blocks of four. Any final one to three positions use the same row-by-row tail logic as before. Selection, page allocation, page fills and the final combine kernel are unchanged. The configuration is fixed before CUDA graph capture and applies to prefill, tool input and verification. It adds no persistent buffers. Omit the switch to use the four-head implementation.

## Accuracy and memory checks

[The CUDA check](../tests/edge_attention.cu) generated KV data for 262,144 positions and compared both production specializations across [98 batches](../benchmarks/v67-edges.csv) in two independent processes. It covered every position through 2,304, including the dense transition, and batches of 1, 2, 3, 4, 6, 8, 240 and 256 ending at 2,053, 150,000, 192,574, 251,669 and 262,144. Later positions used 512 distinct sampled blocks per query. Both paths received the same queries, KV data and selected indices.

All **1,042,443,840** used partial FP32 words and **160,694,272** combined outputs matched bitwise. The comparison included all four output layout and reduction modes as well as the unwritten slots and guard words. Compute Sanitizer memcheck reported zero errors on two additional batches covering positions 2,051–2,053 and 262,141–262,144. The sanitizer run covered the test executable at these two boundaries only.

## Counters and locality

[Nsight Compute measurements](../benchmarks/v67-edge-compute.csv) use synthetic selections in a 192,574-token context. Each probe covers one launch per specialization with 33 possible splits, including the partial tail. They are separate from both the full-session trace and the unprofiled benchmarks.

| Positions | Heads | Global load sectors | L2 read sectors | DRAM read MB | Registers/thread | Occupancy | Profiler time µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 4 | 105,897,984 | 71,394,556 | 1,073.91 | 127 | 31.94% | 1,514.56 |
| 256 | 8 | 69,824,512 | 38,025,975 | 1,072.14 | 235 | 16.46% | 1,502.30 |
| 2 | 4 | 827,328 | 562,269 | 8.88 | 127 | 33.57% | 20.704 |
| 2 | 8 | 545,504 | 312,144 | 8.52 | 235 | 17.99% | 21.184 |

With 256 positions, global load sectors fell 34% and L2 read sectors fell 47%. DRAM reads fell just 0.16%. Warp instructions rose from 330.42 to 343.48 million, and the share of stalls waiting on long-latency memory dependencies rose from 19.28% to 27.03%. Both paths recorded zero local load sectors. Fewer duplicate reads can help when a real selection repeatedly visits the same KV blocks. Register pressure and lower occupancy can cost time when accesses are scattered. The observed narrow probe was slightly slower despite fewer loads.

## Actual selections and verification

The [full review trace](../benchmarks/v67-sweeps.csv) measured all 751 full prompt chunks, including 7,510 attention launches. The grid changed from 33 × 4 × 256 to 33 × 2 × 256. The [other launch counts and shapes](../benchmarks/v67-shapes.csv) were unchanged. The final 318 input tokens are included in request timing but fall outside these sweeps.

| Starting token | Four heads, tiles | Eight heads, tiles | Four heads, sweep | Eight heads, sweep |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4.513 s | 4.333 s | 60.027 s | 59.872 s |
| 68,864 | 4.217 s | 4.016 s | 57.173 s | 56.665 s |
| 132,352 | 2.910 s | 2.769 s | 40.482 s | 40.111 s |
| 176,128 | 1.080 s | 1.034 s | 15.188 s | 15.143 s |
| Total | 12.720 s | 12.152 s | 172.871 s | 171.790 s |

Attention tiles saved **0.569 seconds (4.47%)** in the profile. The complete sweep span fell 1.081 seconds. Other kernels also ran at different speeds between these traces. The union of kernel time went from 171.024 to 169.955 seconds. The new trace recorded 29.636 GB of explicit CPU-to-GPU transfers in 4.605 seconds, with 0.736 seconds outside kernel execution. Device copies moved 183.052 GB. CPU gather took 0.380 seconds. Copy time can overlap other work. These totals exclude direct reads of mapped host memory.

| Verification width | Rounds | Exclusive ms, four heads | Exclusive ms, eight heads |
| ---: | ---: | ---: | ---: |
| 1 | 944 | 91.110 | 95.883 |
| 2 | 889 | 147.693 | 149.494 |
| 3 | 241 | 54.314 | 55.543 |
| 4 | 143 | 41.066 | 41.260 |
| 6 | 136 | 52.306 | 50.508 |
| 8 | 76 | 38.142 | 37.787 |

The [verification timeline](../benchmarks/v67-verification.csv) shows a different tradeoff. The two most common widths regressed by 6.57 ms in total. Only widths six and eight improved. [Every verification step](../benchmarks/v67-targets.csv) retained its width and node count. The [audit](../benchmarks/v67-audit.csv) and [hashes](../benchmarks/v67-checks.csv) matched all 61,623,680 ranked expert selections and the recorded target draws byte for byte. The unchanged sampler, rollout and KV counters check the live history. The synthetic test checks intermediate values at selected positions.

## Unprofiled fresh processes

The control uses every switch in the [v66 grouped configuration](RECURRENT_PREFILL.md). Both arms load the same executable, weights, draft, vocabulary and target settings. Only the candidate enables eight heads. The v57 column is a historical comparison. Streaming counts visible first-to-last intervals. Follow-ups measure 2,979 visible tokens over three request-start to last-token waits, including tool ingestion.

| Metric | v57 | Same-build control | Eight-head | Target |
| --- | ---: | ---: | ---: | ---: |
| 150K prefill | 155.853 s | 133.378 s | 132.870 s | 100 s |
| 192,574 prefill | 209.550 s | 176.896 s | 176.691 s | 135 s |
| Agent generation | 186.734 | 192.012 | 191.663 | 300 tok/s |
| Agent follow-ups including waits | 143.763 | 148.385 | 148.245 | 200 tok/s |
| Fixed generation | 316.322 | 311.234 | 314.375 | 316 tok/s |
| Slowest fixed reply | 300.950 | 293.965 | 297.872 | 300 tok/s |

[Start times](../benchmarks/v67-attempts.csv) establish execution order. Each new process computes the entire opening from empty state. The fixed case evaluates 150,000 tokens with 512 output positions reserved, then reuses its own prefix five times. The review opens with 192,574 tokens from 74 files and reaches 199,194 tokens over four turns. Setup includes model time and initial tokenization. Fresh TTFT begins after setup and measures the native request through the first visible token. Follow-up TTFT starts before reading and tokenizing the new tool input. The [process timings](../benchmarks/v67-trials.csv) include setup, all replies and exit.

| Process in order | Model s | Setup s | Tokenize ms | Prefill s | TTFT s | Process s | Pooled tok/s | Worst turn | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Review control A | 6.021 | 7.524 | 99.560 | 173.559 | 174.991 | 215.646 | 192.677 | 182.061 | 148.977 |
| Review eight-head A | 6.136 | 7.647 | 95.924 | 175.742 | 177.174 | 218.107 | 191.804 | 180.488 | 148.487 |
| 150K eight-head A | 6.120 | 9.061 | 24.758 | 132.772 | 134.091 | 153.830 | 314.517 | 297.909 | — |
| 150K control A | 6.236 | 9.174 | 23.793 | 133.322 | 134.641 | 154.459 | 310.775 | 293.965 | — |
| 150K control B | 6.065 | 8.976 | 25.049 | 133.434 | 134.755 | 154.282 | 311.695 | 297.652 | — |
| 150K eight-head B | 6.323 | 9.279 | 24.011 | 132.968 | 134.298 | 154.216 | 314.233 | 297.872 | — |
| Review eight-head B | 6.159 | 7.682 | 96.614 | 177.641 | 179.074 | 219.684 | 191.522 | 180.806 | 148.003 |
| Review control B | 5.856 | 7.368 | 97.879 | 180.233 | 181.671 | 222.192 | 191.352 | 181.168 | 147.798 |

One additional [control stopped](../benchmarks/v67-exclusions.csv) during its sixth reply at the verification graph headroom check. The fifth reply ended with 664 MiB free. The failed check measured less than 640 MiB and did not log the exact byte count. Its prefill took 134.433 seconds and its process ran for 154.671 seconds. A new process with the same executable, arguments and unmodified floor completed all six replies. The five completed ID sequences, expert and KV counters from the failed run matched the repeat. Control B in the table is the complete repeat. This leaves the safety failure visible in the timeline and out of paired throughput rates. The cause of the transient memory change remains unknown.

The two fixed openings saved 0.55 and 0.47 seconds. The review opening took 2.18 seconds longer in one order and 2.59 seconds less in the other. Mean process time moved from 154.370 to 154.023 seconds for fixed and 218.919 to 218.895 seconds for review. Mean full-process throughput was 13.84 and 20.63 visible tok/s respectively with eight heads. Four starts per workload offer little information about a difference of this size.

| Eight-head replies | Min / median / max tok/s | Slowest 64 intervals tok/s | Per-reply p50 gap ms | Per-reply p95 gap ms | Warm TTFT range ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 297.87 / 312.26 / 371.14 | 221.54 | 0.002–0.008 | 17.28–18.56 | 0.323–0.391 |
| Review | 180.49 / 193.86 / 205.32 | 121.39 | 6.20–6.57 | 13.69–14.70 | 1,533–1,769 |

The [per-width data](../benchmarks/v67-rounds.csv) show 2,085 of 3,012 draft tokens accepted, 615 rollbacks and 504 draft skips per review. The fixed case accepted 1,624 of 1,944 over 507 rounds with 160 rollbacks. Neither had any fallbacks. Review target work averaged 20.640 seconds against a 15.037 second total streaming budget. The [tool input waits](../benchmarks/v67-waits.csv) also leave follow-ups 5.20 seconds above their budget. All generated IDs, output bytes, stop conditions, task checks and cache counters matched. The same known quality limitations apply.

[Hardware measurements](../benchmarks/v67-hardware.csv) recorded PCIe 3.0 ×8 during the test. The two candidate review prefills averaged about 0.14 CPU cores at 100% median GPU activity, 1,320–1,335 MHz and 294–297 W. Median GPU RX rose from 16,064–16,406 KiB/s during prefill to 0.94–1.16 million KiB/s during the first reply. Each review requested 18.774 GB of expert fills and 3.649 GB of KV fills. The fixed runs requested 1.744 GB and 0.517 GB.

Minimum free memory at completed reply checks was 664 MiB for the fixed runs and 784 MiB for the review. Peak sampled device usage was 23,338 and 23,218 MiB respectively. Across both candidate workloads WDDM dedicated memory peaked at 22.40 GiB, shared memory at 23.04 GiB and the process working set at 48.81 GiB. Available physical RAM stayed above 65 GiB.

## Decision

Keep four heads for further work. Eight heads reduced duplicates but did little for the full review and missed both fixed speed thresholds. Further attention work should control register pressure and separate prompt and verification dispatch. The next measured opportunity on the host is to move the start of expert uploads earlier while the CPU packs other layers. Keep setup time separate from the prompt timer. The review still spends most of prefill on grouped Q8 and routed products.
