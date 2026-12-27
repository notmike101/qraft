# Grouping prompt experts across two chunks

[Reproduction and evidence](../benchmarks/README.md#v65-two-chunk-expert-groups) · [Previous experiment](PAIRED_ROUTES.md) · [Roadmap](OPTIMIZATION_ROADMAP.md) · [Qualification](PERFORMANCE_GOAL.md)

**Two-chunk expert dispatch shortened fresh prefill in both orders at both lengths.** It saved 5.93 seconds (4.21%) on 150K and 6.95 seconds (3.67%) on the review. Mean process times fell by 6.02 and 7.14 seconds, respectively. Agent streaming slipped 0.30% and three of twelve fixed replies missed the 300 tok/s floor. Keep the switch experimental.

## Independent starts

The [v65 engine](https://github.com/notmike101/qraft/commit/c629ace5ae841b8609cf50619c33bd38ad7abe07) runs the Qwen4-35B-A3B UD-Q4_K_XL target with the existing BF16 draft, tokenizer, sampler, seeds, context limits and 640 MiB free-memory check. The paired control uses the v64 settings in the **same executable** as the candidate. Only the latter sets `--route-window`. The v57 column is an earlier qualified reference. Changes against v57 include all intervening experiments.

| Metric | v57 | Same-build control | Window | Target |
| --- | ---: | ---: | ---: | ---: |
| 150K prefill | 155.853 s | 140.942 s | 135.012 s | 100 s |
| 192,574 prefill | 209.550 s | 189.302 s | 182.355 s | 135 s |
| Agent generation | 186.734 | 191.966 | 191.388 | 300 tok/s |
| Agent follow-ups including waits | 143.763 | 148.629 | 148.154 | 200 tok/s |
| Fixed generation | 316.322 | 314.195 | 314.791 | 316 tok/s |
| Slowest fixed reply | 300.950 | 297.248 | 299.772 | 300 tok/s |

All [timed processes](../benchmarks/v65-attempts.csv) ran sequentially on one RTX 3090 without a profiler. Each started with an empty context and evaluated the entire input. Load and tokenization have separate clocks. Request TTFT starts after setup. Full process time includes startup, all requests and exit. These timers overlap. Streaming divides the sum of visible intervals by total time from first to last visible token in each reply. Follow-ups divide the 2,979 visible tokens on turns two through four by their total request times including first-token waits.

| Process in order | Model s | Setup s | Tokenize ms | Prefill s | TTFT s | Process s | Pooled tok/s | Worst turn | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 150K window A | 6.128 | 8.955 | 24.802 | 132.510 | 133.831 | 153.285 | 317.382 | 300.953 | — |
| 150K control A | 6.393 | 9.373 | 23.995 | 139.513 | 140.829 | 160.687 | 314.642 | 300.328 | — |
| Review control A | 6.185 | 7.647 | 96.649 | 187.570 | 189.000 | 229.695 | 192.229 | 180.930 | 148.863 |
| Review window A | 6.217 | 7.733 | 98.254 | 181.947 | 183.381 | 224.182 | 191.427 | 180.565 | 148.008 |
| Review window B | 5.950 | 7.454 | 96.897 | 182.763 | 184.197 | 224.675 | 191.349 | 180.204 | 148.301 |
| Review control B | 6.099 | 7.643 | 104.701 | 191.035 | 192.468 | 233.443 | 191.705 | 181.104 | 148.396 |
| 150K control B | 6.340 | 9.294 | 23.115 | 142.372 | 143.687 | 163.422 | 313.750 | 297.248 | — |
| 150K window B | 6.385 | 9.299 | 23.930 | 137.513 | 138.830 | 158.781 | 312.243 | 299.772 | — |

The [request audit](../tools/trials65.py) checks native and loaded library identities, model and draft fingerprints, exact options, source and feedback bytes, target IDs, rendered output, task checks, stops, seeds, schedules and transfer counters. The 74-file review grows from 192,574 to 199,194 tokens. It emits 1,536, 612, 1,185 and 1,182 visible tokens. The first turn reaches the cap and the rest end at EOS. The 150K processes use seeds 16–21 and reserve 512 positions per reply. Only replies two through six reuse that process's prefix.

The same four cue checks passed in each review. Matching the historical output preserves its strengths and mistakes. The [pytest incident](PAIRED_ROUTES.md#independent-pytest-incident) was a separate held-out check of v64. It has not been rerun on this schedule. The three near-capacity conversations also remain outside this comparison.

### Review and fixed reply timing

The review saved **5.62 s** in the first comparison and **8.27 s** in reverse order. Mean fresh TTFT dropped from 190.734 to 183.789 s and full process time from 231.569 to 224.429 s. The entire session produced 20.12 visible tokens per second including setup. Candidate follow-up TTFTs ranged from 1.536 to 1.772 s. They include processing the same three [tool inputs](../benchmarks/v65-waits.csv). Review streaming decreased 0.80 and 0.36 tok/s in the two pairs. The candidate has no decode optimization and the differences are small relative to the overall gap.

At 150K the prefill savings were 7.00 and 4.86 seconds. Mean TTFT fell from 142.258 to 136.331 s and mean process time from 162.055 to 156.033 s. The ten warm TTFTs with the switch ranged from 0.318 to 0.398 ms. The first candidate process cleared both generation thresholds, but the second recorded **299.772, 299.935 and 299.976 tok/s** on seeds 16, 17 and 20. Even a shortfall under one millisecond fails the per-reply test.

| Candidate replies | Median tok/s | Min–max tok/s | Worst 64-interval window | Median gap per reply | p95 gap per reply |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 fixed | 313.39 | 299.77–375.74 | 221.64 tok/s | 0.002–0.008 ms | 17.10–18.63 ms |
| 8 agent | 193.65 | 180.20–204.79 | 121.09 tok/s | 6.19–6.56 ms | 13.73–14.75 ms |

The short gaps include multiple tokens emitted together after successful verification. [Every turn](../benchmarks/v65-trials.csv) is included. Neither workload required a full-logit fallback.

## Why combine only the expert work?

The [earlier offline test](PAIRED_ROUTES.md#does-a-larger-expert-batch-help) found that two chunks sent together to the same experts reduced gate and up time about 16%. That suggested a possible six-second saving on the review before accounting for the rest of the request. More positions make it easier to fill the existing eight- and sixteen-row tiles and reuse a weight block. Each token still executes its eight ranked routes and the shared expert. The packed weights, product rounding and final accumulation order stay unchanged.

A wider recurrent step or attention query would also change state scheduling. The [engine](../src/engine.cuh) keeps these steps at 256 positions.

1. Run token expansion and per-layer embeddings on their existing paths in layers 0 and 1. Never group across a sweep boundary. Odd chunks, the end of the prompt, known tool-input batches and decoding keep the existing path.
2. For layers 2 through 39, advance the first chunk through the attention or Gated DeltaNet update and prepare its feed-forward input. Do the same for the next chunk, using the state left by the first. Preserve each residual and injection coefficients.
3. Feed 512 positions through the router, routed gate, up and down projections and shared expert. Scatter to the original position and rank. Apply the two residual updates and record features separately. The next layer can now read the two updated residuals. Graphs use separate keys for paired and ordinary passes over a layer.

### Memory ownership

| Owner | Lifetime and bounds |
| --- | --- |
| Two input records per position | `scratch.shared` holds token and position records through the paired layers. Each input record fits in half the slot. The combined shared expert writes elsewhere. |
| Two residuals | The first uses `scratch.res`. The second occupies the upper 8 MiB of `scratch.routed`. The residual projection scratch in that buffer ends before the second residual. |
| Two feed-forward inputs | Each chunk gets disjoint 2,048-float input rows in `scratch.up` and 260-float injection rows in `scratch.act`. Their values survive the other half's attention. |
| Router, expert products and shared output | Attention has finished on the same stream. Its partial buffer supplies 107,513,856 bytes of 139,493,376 available. This includes a 46 MiB [gate panel](../src/route_pair.cuh). The [down activation](../src/grouped.cuh) uses 11.5 MiB of the existing 12 MiB projection workspace. |

At 512 positions there are 4,096 assignments. An expert can see at most 512 distinct positions. Each expert can waste up to three slots in a long tile, so there are at most (4,096 + 3 × 256) / 8 = 608 long tiles. Each expert has at most one short tail. Including tails the total tile bound is (4,096 + 7 × 256) / 8 = 736, within the existing list of 768. Provisioning separates 1,216 long panel rows from the 256 possible short rows. The maxima need not occur together.

[Gate checks](../benchmarks/v65-gate.csv) compared 335,544,320 FP32 outputs with the original GGUF calculation on the five recorded windows per layer across both arms. [Down checks](../benchmarks/v65-down.csv) covered 150,994,944 outputs across Q5_K and Q6_K, five real windows and four constructed extremes for each type. These include concentrated, uniform, 256-short-tail and 608-long-tile distributions. Every compared word matched. Guard regions remained intact. This is bounded evidence for the exercised paths.

No new persistent model tensor is necessary. Graph capture and other runtime resources still matter. Minimum free memory at the review reply boundaries fell from **808 to 784 MiB**. The fixed minimum fell from **686 to 664 MiB**, only 24 MiB above the guard. All eight processes completed. Reclaiming prefill-only graphs after synchronization is worth testing before allocating more scratch.

Each review used the original 8,243-slot expert cache, with no forced resident quota. It recorded 8,972 expert misses and 445,474 KV misses. The corresponding demand was 18.774 and 3.649 GB. The control and window path had identical fills, KV counters, and layer-sweep weight copies. The gate and up kernels reuse weights within the batch. The change does not issue any new speculative prefetch. Retaining fewer expert slots to pay for scratch would put these results at risk.

The [hardware samples](../benchmarks/v65-hardware.csv) recorded PCIe 3.0 ×8 under load. Both candidate review prefills reached 100% median GPU activity at 1,328–1,335 MHz and 296–297 W, with the process using about 0.14 CPU cores. During the first review reply the CPU used about one core and median GPU RX reached 977,441–1,118,017 KiB/s, versus 15,771–15,820 during prefill. The samples can miss short bursts. The demand counters above cover a different interval.

Peak sampled whole-device usage was 23,218 MiB on the review and 23,338 MiB on the fixed runs. Across the candidates, WDDM dedicated memory peaked at 22.40 GiB and shared at 23.04 GiB. The largest sampled working set was 48.81 GiB and host available memory stayed above 66 GiB. These host and device counters have different definitions.

## What changed in Nsight Systems

Both traces cover four [sweeps](../benchmarks/v65-sweeps.csv) of 269, 248, 171 and 63 full chunks. Together they account for 192,256 input tokens. The other 318 contribute to request prefill, outside this table. The separate v65 diagnostic recorded the ranked routes and sampler decisions. All [61,623,680 ranked expert IDs](../benchmarks/v65-checks.csv) matched the earlier full route capture byte for byte. The sampler log matched v64, including [the audit of confidence, observations and scheduling](../benchmarks/v65-audit.csv).

| Sweep start | Control gate/up + staging | Window gate/up + staging | Control down + activation | Window down + activation |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 13.138 s | 11.093 s | 9.046 s | 8.030 s |
| 68,864 | 12.391 s | 10.383 s | 8.537 s | 7.526 s |
| 132,352 | 8.701 s | 7.230 s | 5.967 s | 5.222 s |
| 176,128 | 3.204 s | 2.670 s | 2.202 s | 1.931 s |
| Summed kernels | 37.434 s | 31.377 s | 25.752 s | 22.709 s |

Total launches fell from 1,487,731 to 1,182,667, including 29.7 ms of route logging on the new path. Summed gate/up time with staging fell **16.2%** and down with activation fell **11.8%**. Other work varied too. Grouped Q8 kernels went from 73.258 to 71.574 s. The attention kernel took 12.567 s and the recurrent update 11.248 s. Keep the savings from these single traces separate from the unprofiled comparisons.

The sweep spans fell from 187.752 to 175.939 s. Their GPU kernel unions fell from 185.692 to 174.107 s. Of 4.599 s of explicit host-to-device transfers in v65, 3.864 s overlapped kernels and **0.735 s** fell outside them, up from 0.670 s. Both traces transferred 29.636 GB to the device in these sweeps. Host gathering consumed 0.377 s on its own timeline. Concurrent transfers can still slow running kernels through contention. Only looking at transfer duration would overstate the directly exposed time.

## Why coding-agent generation is slower

Each fixed process needed 507 rounds for 2,125 visible intervals. Each review needed 2,429 rounds for 4,511 intervals. That is **4.191 versus 1.857** intervals per round. This differs slightly from the [frozen v57 schedule](PERFORMANCE_GOAL.md) because the later scheduler can skip the draft. The window switch preserves both schedules.

| Work per process | Fixed | Review |
| --- | ---: | ---: |
| Width 1 / 2 / 3 / 4 / 6 / 8 | 45 / 122 / 62 / 31 / 62 / 185 | 944 / 889 / 241 / 143 / 136 / 76 |
| Widths 1 and 2 | 32.94% | 75.46% |
| Accepted / proposed | 1,624 / 1,944 | 2,085 / 3,012 |
| Skips / rollbacks | 0 / 160 | 504 / 615 |

The [width calculation](../tools/yield65.py) first counts one target step plus accepted proposals per round. The difference in these gross counts splits into the change in width frequency times mean yield at each width, and the change in yield at that width times mean frequency. This is symmetric in the two tasks. Of a **2.334** interval gap, **2.103** comes from the width distribution, **0.242** from agreement within each width and **−0.011** from first-token and EOS accounting.

Width depends on predicted agreement. Forcing wide verification on weak guesses can waste work. The [independent all-position draft replay](DRAFT_SKIPS.md#what-the-draft-gets-right) measured 62.87% correct first guesses on the review versus 90.45% on the fixed task. The [observed gross rates](../benchmarks/v65-yield.csv) group rounds the scheduler selected. They cannot predict what forcing the same width elsewhere would earn.

On the review, generating 4,511 intervals at 300 tok/s allows 15.037 seconds. The unprofiled candidate spent **20.659 seconds** in target verification alone, 2.729 s in drafting and scheduling, 80 ms in sampling, 13 ms submitting rollbacks and 87 ms in history updates and waits. Whole-round counters end at a slightly different point from the last visible token. At unchanged costs, the review needs about 2.91 useful intervals per round, or 6.19 ms at the current yield.

In the [profiled verification](../benchmarks/v65-verification.csv), widths one and two occupied 13.122 s of the 20.221 s kernel union. Counting only time with a single kernel active, `jointPanel` cost 0.977 s, `narrowInput` 0.921 s and `copyPlanes` 0.532 s at those widths. Another 0.740 s had concurrent kernels. Across all widths, `copyPlanes` alone occupied 0.923 s. These costs, the [target ranges](../benchmarks/v65-targets.csv) and the unprofiled round measurements use different clocks. They cannot be added together.

### Testing proposals from the committed prefix

We revisited [reply-only lookup](SHIFT_GATE.md#cpu-prompt-lookup) with Qraft's current scheduler, including an option to index the entire prefix. The [CPU tokenizer](../tests/history65.cpp) reconstructs the opening and three tool inputs. The [offline replay](../tools/lookup65.py) adds each input when its turn starts and appends only committed tokens through the current anchor. It keeps the latest 32 endpoints for a four-token key. Among earlier endpoints it chooses the longest suffix match up to 32 tokens. Ties prefer the most recent endpoint. The copied continuation must already fit in the observed text. The target checks each proposal after selection.

The original v62 recording of the older agent schedule predicted 2,427 rounds, missing two. This is the [known sensitivity](DRAFT_SKIPS.md#what-replay-predicted) of draft scores to the accepted path. We discarded those estimates, captured a fresh v65 agent choice audit and required byte-identical sampler logs. The new no-lookup replay matches the live width, bypass and committed count at **every visited agent anchor**. The v62 fixed archive already reproduces all six width histograms and all proposal, acceptance, skip and round totals. Output IDs agree across both archives and both new starts on each workload.

The [12 policies](../benchmarks/v65-lookup.csv) combine reply-only or full history, minimum match lengths of 4, 8 or 12 tokens and target widths of 4 or 8. They keep the existing tail skip first. For sensitivity the [cost model](../benchmarks/v65-lookup-cost.csv) uses each process's per-turn average cost by width, with either zero or 1.25 ms of credit per replaced draft. It charges nothing for indexing, search or missed feature processing. Changes in route traffic or later draft scores are outside the model.

**None improved both workloads**, even at the larger credit. Full-history lookup with a four-token match and width eight **added 1.040–1.047 s** to the agent estimate. The best agent result, a reply-only eight-token match and width four, saved an estimated 9.65–9.79 ms at a cost of 50.17–50.87 ms on the fixed prompt. These are estimates, so we did not add lookup to the running engine.

## Projection and recurrence experiments

### Sharing activations across Q8 warps

The [projection breakdown](../benchmarks/v65-products.csv) distinguishes products that share launch dimensions by the compiled reduction length. The three large projections account for **49.302 summed seconds**. Gated DeltaNet QKV and gate comprise 29.556 s, sparse attention query 6.626 s and the 4,096-input output projections 13.119 s. Activation staging for all grouped Q8 products consumes another 1.800 s.

The [CUDA test](../tests/shared_input.cuh) asks if sharing a 128-feature strip across warps saves more than its synchronization costs. It compares direct reads, asynchronous copies to one and two shared buffers, block sizes, unroll factors, occupancy limits and conversion of stored FP16 scales to FP32 ahead of the product. The event includes packing and any scale expansion. It preserves each lane's sequence of FP32 operations.

Four processes rotated four copies of the actual matrices. Each used independent generated activations at 256 and 240 positions, checked all 14 alternatives against the reference, then ran eight timed passes alternating both orders. All 625,737,728 candidate output floats matched. **No variant improved median time for any of the six shapes.** None won more than three of eight seed/order comparisons. See the [2,880 event samples](../benchmarks/v65-shared.csv) and [paired results](../benchmarks/v65-shared-summary.csv).

[Nsight Compute](../benchmarks/v65-shared-compute.csv) measured the 256-position DeltaNet input product. Pre-expanding scales reduced warp instructions from 479.67 to 466.94 million in the product, but added conversion work and lost 3.07% overall in the event test. Double buffering in arm 7 reduced global load sectors from 217.06 to 66.06 million. L2 read sectors remained close to 64 million. Warp instructions increased to 507.84 million and barrier stalls reached 5.38% despite zero shared load bank conflicts. The arm took 7.22% longer. Leave both approaches in the test executable.

### Sharing recurrent inputs without reordering time

The [recurrent experiment](../tests/delta_group.cu) tests whether nearby state rows can share queries, keys and gate coefficients while processing time in order. It tries 20 variants at each length. Four seeds, two orders and four timed passes per order produced [1,344 samples](../benchmarks/v65-delta.csv). Each event times four consecutive chunks, after a reset outside the event. Starting from nonzero state, every variant matched the original on every chunk boundary, including **335,544,320 state floats and 650,117,120 output floats** plus guards. The input is synthetic and has the same shape as the output of the convolution and preparation steps.

Arm 15 uses two rows per 16-lane group, unrolling four sequential steps. Each lane carries two of the original partial sums, combines the original XOR-16 pair locally and then uses the same XOR-8 through XOR-1 steps. It won all eight [paired comparisons](../benchmarks/v65-delta-summary.csv) at each length. The 256-position median fell from 378.47 to 204.03 µs, a 46.02% median paired saving. At 240 positions it fell from 356.38 to 192.00 µs, a 46.18% saving.

[Compute counters](../benchmarks/v65-delta-compute.csv) show that arm 15 reduced warp instructions from 68.36 to 35.59 million and global load sectors from 36.77 to 9.50 million. L2 read sectors fell from 6.88 to 2.17 million. Registers per thread rose from 37 to 56, achieved occupancy fell from 73.49% to 25.96% and neither kernel showed local loads. A proportional saving on the profiled recurrence would be about 5.18 s on the review. **All v65 engine runs used the original recurrence.** Test the new version with fresh state, the actual model, post-prefill continuation and unchanged rollback before claiming any session saving.

## Decision

Relative to the older qualified v57 measurements, fresh prefill is 13.37% shorter at 150K and 12.98% shorter at 192,574. Against current controls two-chunk dispatch saved time in every fresh comparison, at a cost in memory headroom. The two pairs establish the observed range only. Agent generation and follow-ups both regressed slightly against the same-binary control.

Keep the results for the next experiment and leave v57 qualified. Omit `--route-window` to return to single-chunk expert dispatch with the v64 settings. Preserve the v4-slim fallback. Another 35.01 s and 47.36 s must come out of mean cold prefill. The review needs to save 8.53 s of streaming or 5.21 s on follow-ups for those respective gates. Those intervals overlap. No implementation can qualify from a single process, kernel timing or simulated draft saving.
