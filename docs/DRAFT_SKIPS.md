# Can a better draft close the agent speed gap?

[Performance goal](PERFORMANCE_GOAL.md) · [Prior work](ROUTED_DOWN.md) · [Reproduction](../benchmarks/README.md#v62-draft-coverage-and-target-only-rounds)

**The 74-file review streamed at 192.25 tok/s with draft skipping and 189.48 without it, a 1.46% improvement in two pairs.** Follow-ups including first-token waits reached 148.49 tok/s. Fixed replies averaged 311.54 tok/s, with two below 300. The combined [performance goal](PERFORMANCE_GOAL.md) remains open. The v62 switch is experimental. Keep v57 and v4-slim available.

Against the older v57 measurements, this configuration streamed 2.96% faster on the agent review, with fresh prefill 5.41% shorter at 150K and 6.85% shorter at 192,574 tokens. Those comparisons span multiple engine revisions and different runs. The prefill improvements come from earlier work. The skip rule first runs **after** the first visible token.

## Fresh paired runs

The v62 executable comes from [`3c7add5`](https://github.com/notmike101/qraft/commit/3c7add50c8528fdbd978841abca91af6c20d2f50). Both settings use the same Qwen4-35B-A3B UD-Q4_K_XL target, BF16 DFlash2, RTX 3090, original sampling, fixed seeds, full KV history and demand-based expert retention. The control uses the [v61 settings](ROUTED_DOWN.md). The candidate adds `--tail-skip`. All eight trials are single-user, unprofiled and sequential. The first review pair ran candidate then control, followed by the four fixed processes, then the second review pair in reverse order.

[Per-request evidence](../benchmarks/v62-trials.csv) separates model loading, tokenization, prefill, request-to-first-token, last visible token, wall time, hardware headroom and output fingerprints. Streaming speed pools visible intervals over the time from first to last visible token of each reply. First-token waits enter the follow-up rate and the full process clock. The first-token request timer excludes initial model setup. Load, tokenization, prefill and request timing can overlap. Adding all the columns double counts some work.

The [audit script](../tools/trials62.py) checks input histories, output IDs, rendered bytes, seeds, stopping points, task checks, draft vocabulary, current GPU libraries, expert retention and profile settings. It verifies exact schedules and transfer counters across repeats of each arm. The candidate and control are allowed to take different routes through speculative verification on the agent session. Both use the same target top-20 sampler with full logits available on fallback. The four review checks are cue checks. Matching all outputs preserves the [known limitations](PACKED_ACTIVATIONS.md#correctness-and-scope) of the earlier answers.

### 74-file cache investigation

Every run grew from 192,574 to 199,194 occupied tokens with the original repository, task, tool feedback and seeds 16–19. Each had 4,515 visible tokens (1,536, 612, 1,185 and 1,182). The first turn reached its cap. The other three reached EOS. Every turn passed its original cue checks.

| Process in order | Fresh prefill s | First token s | Wall s | Pooled tok/s | Worst turn | Follow-ups incl. waits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Candidate A | 194.637 | 196.071 | 236.665 | 192.455 | 181.774 | 148.882 |
| Control A | 197.443 | 198.873 | 239.893 | 189.129 | 177.726 | 147.145 |
| Control B | 197.097 | 198.521 | 239.572 | 189.834 | 178.983 | 147.261 |
| Candidate B | 195.767 | 197.193 | 237.837 | 192.051 | 181.556 | 148.097 |

Both candidate runs beat both controls on pooled visible speed. Streaming took 23.464 s on average, down from 23.807 s. **The skip policy accounts for a measured 343 ms difference in streaming.** Fresh prefill took 195.202 versus 197.270 s and preceded the switch. Treat this portion of the wall-time difference as run variation. The full candidate process averaged 237.251 s or 19.03 visible tokens per second including setup, fresh prefill and tool waits.

| Turn, pooled across both starts | Control tok/s | Candidate tok/s | Candidate mean first token | Skips per run | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trace the cache | 178.35 | 181.67 | 196.632 s | 188 | 669 / 1,009 |
| Analyze PCIe traffic | 190.88 | 195.60 | 1.548 s | 66 | 283 / 394 |
| Estimate a speed bound | 204.38 | 204.96 | 1.757 s | 125 | 589 / 798 |
| Write the handoff | 190.29 | 193.17 | 1.743 s | 125 | 544 / 811 |

Across eight candidate turns the median was 194.43 tok/s, the range 181.56–205.13 and the worst 64-interval window 121.04. Within a turn the median gap between visible tokens ranged from 6.20 to 6.49 ms and p95 from 13.69 to 14.64 ms. The three [tool-input waits](../benchmarks/v62-waits.csv) include 600, 744 and 744 known-input rows in batch mode. The worst follow-up TTFT was 1.761 s. Pooling the three follow-up request times gives 148.488 tok/s with skips versus 147.203 without.

### Where the 343 ms came from

| Mean over two agent processes per setting | Control | Candidate | Change |
| --- | ---: | ---: | ---: |
| Proposer and scheduling | 3,341.85 ms | 2,725.04 ms | −616.80 ms |
| Target verification | 20,315.10 ms | 20,562.68 ms | +247.59 ms |
| Sampling and output | 72.44 ms | 78.32 ms | +5.88 ms |
| Rollback submission | 12.62 ms | 12.30 ms | −0.32 ms |
| History update and waits | 63.96 ms | 84.62 ms | +20.66 ms |

The [phase counters](../benchmarks/v62-trials.csv) cover whole verification rounds. The streaming clock stops at the final visible token, so its endpoints differ slightly. In each candidate run 504 skips increased the number of rounds from 2,358 to 2,429. Acceptance rose from 2,156/3,173 (67.95%) to 2,085/3,012 (69.22%), but absolute accepted tokens fell by 71. Rollbacks fell from 672 to 615. Expert traffic fell from 18.827 to 18.774 GB, with 8,972 misses versus 8,997. KV reads fell from 3.676 to 3.649 GB. These are logical byte counts from the engine.

At 300 tok/s, the 4,511 visible intervals allow **15.037 s**. Measured target verification alone exceeded that by **5.526 s**. The [per-width breakdown](../benchmarks/v62-rounds.csv) shows 944 width-one and 889 width-two rounds in the candidate. Further improvement requires cheaper target evaluation or fewer target rounds. Eliminating the entire remaining draft cost would still fall short at these verification costs.

### The fixed 150K replies

Each of four independent processes evaluated all 150,000 prompt tokens from an empty cache. Each generated six replies with a 512-token cap, reusing its own prefix for replies two through six. The [checkpoints](../benchmarks/v62-chunks.csv) include the last 240 positions.

| Process in order | Fresh prefill s | First token s | Wall s | Pooled tok/s | Worst tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control A | 147.075 | 148.394 | 167.962 | 314.122 | 298.38 |
| Candidate A | 147.292 | 148.612 | 168.607 | 309.116 | 294.85 |
| Candidate B | 147.561 | 148.879 | 168.840 | 314.006 | 298.45 |
| Control B | 147.375 | 148.689 | 168.779 | 313.463 | 299.21 |

With the switch on, the 12 replies streamed at **311.542 tok/s**. With it off they reached **313.792 tok/s**. Both settings missed the 300 tok/s floor twice, each time on seed 17. With the switch on, the two misses were 28.066 and 8.339 ms beyond the allowed first-to-last intervals. The candidate's difference in pooled speed changed sign between pairs. No fixed run met both generation thresholds.

All four processes took the same 507 rounds, accepted 1,624 of 1,944 guesses and transferred the same expert and KV bytes. The skip test fired zero times, though the candidate still computed the target probability and tested the guard. This experiment gives no evidence of a fixed-prompt speedup. The fastest result remains in the table alongside the slowest.

### Hardware and memory

Across the eight [sampled processes](../benchmarks/v62-hardware.csv) the GPU negotiated PCIe 3.0 ×8 under load. It ran at a median 100% utilization during prefill, 1,350–1,365 MHz and 293.52–299.43 W. The highest sampled prefill temperature was 79.5 °C. The four first agent replies ran at median 98–99% GPU utilization and 1,680–1,695 MHz. Their median receive rates were 0.90–1.07 million KiB/s. Sampled link traffic and cumulative requested bytes cover different intervals.

Eight workers helped with loading. Once prefill was running, the process used 0.07–0.09 CPU cores on average in the measured windows. The first agent reply used about one core. Resident weights and GPU work dominated the prefill timeline. The [previous full trace](../benchmarks/v61-sweeps.csv) recorded 4.61 s of host-to-device copies during layer sweeps, with only 0.70 s outside GPU kernels. Saving all of that exposed copy time would leave most of the prefill gap.

Minimum free VRAM at reply boundaries was 812 MiB for the agent and 690 MiB for fixed runs, above the 640 MiB gate. Peak sampled whole-device use reached 23,190 and 23,312 MiB respectively. WDDM reported peaks of 22.37 GiB dedicated and 23.04 GiB shared per process across the tests. Those accounting figures include host-backed storage and are separate from device use. Peak working set was 48.79 GiB and minimum available host RAM was 67.15 GiB.

## Prefill experiment with shared quantization coefficients

Gate and up products in the [v61 layer sweeps](../benchmarks/v61-experts.csv) took 42.45 s of summed GPU time. In Q4_K and Q5_K, a weight comes from a half-precision block multiplier, a six-bit scale, a code and a similarly scaled offset. For 32 consecutive weights, only the code changes. The [test kernel](../src/affine_gate.cuh) splits a warp into four groups of eight lanes. Each lane in the group decodes the scale and offset for one of the eight 32-weight subblocks. It then broadcasts the two FP32 values when the warp needs them.

This preserves the weight value exactly. A binary16 multiplier has at most 11 significant bits. The largest integer scale times code is 63 × 31 = 1,953, also at most 11 bits. Both products are exactly representable in FP32 before subtraction. A fused multiply-add performs the final subtraction with a single rounding. The input order and XOR reduction tree stay unchanged.

Two independent processes used real Q4_K gate weights from layer 0 and Q5_K up weights from layer 25. Four seeds sampled eight distinct experts per token from measured route frequencies. Input activations were synthetic. We checked every scattered output against the original GGUF kernel for 240 and 256 positions. **All 552,599,552 FP32 comparisons matched bit for bit**, counting the packed control and 16 variants. All routed and shared experts remain enabled in live inference.

| Format and fastest new arm | Positions | Control µs | Test µs | Paired median time change | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K, 11 | 240 | 557.50 | 570.38 | +2.70% | 0/8 |
| Q4_K, 11 | 256 | 589.63 | 610.23 | +3.08% | 0/8 |
| Q5_K, 13 | 240 | 648.91 | 656.18 | +0.03% | 4/8 |
| Q5_K, 13 | 256 | 679.70 | 688.03 | +1.35% | 2/8 |

[Each sample](../benchmarks/v62-affine.csv) includes 12 launches of both the 5–8 and 1–4 route lists, with one warmup pass and eight timed passes in alternating order. The time columns show medians across seed and process medians. The paired percentages use the median of within-pair ratios, so they can differ from the ratio of the displayed times. Positive `median_gain` in the [CSV](../benchmarks/v62-affine-summary.csv) means faster. The table above shows the increase in time. [Arm 11](../tests/affine_arms.cuh) changes both lists, while arm 13 retains the original short-list kernel.

[Nsight Compute](../benchmarks/v62-affine-compute.csv) showed that arm 11 cut Q4_K long-list warp instructions from 164.49 to 134.23 million and registers per thread from 254 to 168. Achieved occupancy increased from 16.34% to 24.22%, while FMA pipeline activity fell from 44.50% to 33.13%. On Q5_K, arm 13 cut global load sectors from 67.09 to 36.68 million but used 168 registers versus 128. FMA activity fell from 40.89% to 31.44%. Neither comparison recorded local load sectors. The extra shuffle work did not yield a repeatable time saving. **All 16 variants remain isolated in the test harness.**

## What the draft gets right

Qraft uses a BF16 DFlash2 proposer to guess up to seven tokens ahead. The [v55 proposal head](DRAFT_COVERAGE.md) scores 26,624 vocabulary rows at each of the seven positions. A CPU selector rescores the top 16 per position using the previous token. Qraft chooses a target batch width from 1, 2, 3, 4, 6 and 8. Width one evaluates just the current anchor. Wider batches also test a proposed continuation. The first disagreement stops acceptance. Each output token comes from the same full-vocabulary target sampler.

The [audit](../tools/choices62.py) reruns the proposer at each position **after** the reply finishes. Its attention window ends before the current anchor. Every replay receives the current token. It has no access to later answers or tool responses. A separate [CPU experiment](../tests/proposal_replay.cpp) scores the possible draft choices. Only the [offline analysis](../tools/replay62.py) compares those choices to the next output. Live rounds reproduce the baseline batch widths and accepted lengths before we use the replay for experiments.

The [coverage table](../benchmarks/v62-coverage.csv) counts adjacent visible token pairs within each reply. It excludes the first token, EOS and transitions between turns. This comparison includes anchors the live schedule jumped over. It measures first-guess accuracy across the conversation. Actual speculative acceptance depends on which anchors are visited and how many guesses survive together.

| Next visible token | 74-file review | Fixed 150K |
| --- | ---: | ---: |
| Pairs tested | 4,511 | 2,125 |
| Outside the draft vocabulary | 156 | 17 |
| In the vocabulary but outside the top 16 | 326 | 10 |
| First after rescoring | 2,836 (62.87%) | 1,922 (90.45%) |
| Second | 475 | 108 |
| Third to fifth | 447 | 58 |
| Sixth to sixteenth | 271 | 10 |

For 3,523 agent positions the target sampled its highest logit. The greedy proposer matched 2,678 of them (76.0%). When the target sampled a lower rank, the proposer matched just 158 of 988 (16.0%). Most of the misses were already in the small draft vocabulary.

### Can the draft use the same random draw?

An offline test previewed the target sampler's quantile from a private RNG copy. It used that quantile to pick among the draft's top 16 rescored options with a 0.95 cumulative cutoff. At temperature 1 the draft fixed 176 first guesses and lost 314 on the agent review. The full first-guess count dropped to 2,698. On fixed replies it dropped from 1,922 to 1,883.

The [schedule screen](../benchmarks/v62-plans.csv) covers nine selectors, preview weights 0 and 0.5, and marginal rates 175, 200, 225 and 250. Each row describes one turn. Mode 0 is the original greedy selector. Modes 1–4 sample at 0.5, 0.75, 1 and 1.25. Modes 5, 6, 8 and 9 scale the predecessor correction by 0, 0.5, 1.5 and 2 before choosing the highest score. These variations apply only after the low-yield guard becomes active. All positions still use the untempered leader confidence in the planner. The first-guess comparison above applies to every adjacent pair.

With weight 0.5 and rate 250, sampling at temperature 1 **added an estimated 138 ms** over four turns. Halving the predecessor correction saved an estimated 38 ms on the review and added 19 ms to the fixed replies. Neither change went into live inference.

### What a larger draft vocabulary costs

A [standalone CUDA experiment](../tests/draft_table.cu) used the saved head activations and original Q6_K output tensor. Rebuilding the original table reproduced all 744,352 top-16 score and ID pairs bit for bit (6,646 anchors × 7 positions × 16). For larger tables it added missing token IDs in ascending order. The table construction never reads the answers. The draft vocabulary is fixed before generating any answers. The target vocabulary is always 248,320.

| Draft rows | Median projection and selection µs | Corrected / lost first guesses | Agent rounds | Adjusted estimate |
| ---: | ---: | ---: | ---: | ---: |
| 26,624 | 164.72 | 0 / 0 | 2,358 | 23.714 s |
| 28,672 | 175.75 | 12 / 1 | 2,353 | 23.688 s |
| 32,768 | 196.74 | 28 / 6 | 2,348 | 23.703 s |
| 40,960 | 241.52 | 40 / 9 | 2,344 | 23.770 s |
| 53,248 | 306.45 | 46 / 14 | 2,347 | 23.970 s |
| 248,320 | 1,343.82 | 84 / 24 | 2,332 | 26.258 s |

The [event test](../benchmarks/v62-table.csv) times 64 repetitions of the projection, shortlist and merge on the GPU per sample, after four warmups. Each of ten passes uses a different activation. The test alternates increasing and decreasing table sizes. Table packing and input copies happen before timing. The [replay estimate](../benchmarks/v62-extensions.csv) adds the measured median cost difference per round to the v61 width prices. It slightly overcharges the last few positions where a full draft no longer fits. It ignores changes to memory residency, so it cannot establish the feasibility of a larger table in the live engine.

[Nsight Compute](../benchmarks/v62-compute.csv) measured 112.84 MB of DRAM reads and 94.98% of peak DRAM throughput for the current projection kernel. With all rows that rose to 1,019.77 MB and 96.65%. The packed head alone would need another 866 MiB of GPU space. The full vocabulary saved only 26 agent rounds and three fixed rounds. Its projected fixed time rose from 6.772 s to 7.384 s. The live experiment keeps the 26,624 rows.

## Using an old draft to decide whether to make a new one

The [new option](../tests/spec150.cu) is `--tail-skip` in `spec150` or `-TailSkip` in the [agent harness](../tools/bench-agent.ps1). It keeps the v61 prefill path. It needs the SIMD selector, queued replay and a positive draw weight. The measurements use 0.5.

1. Start each turn with an empty draft history for this decision. After at least 16 completed rounds, consider a skip only if fewer than 2.5 positions per round have committed on average. The full eight-position batch must still fit.
2. Check the latest sampled token's share of target probability among the top 20 before top-p truncation. Require a valid shortlist and a share below 0.75. A **copy** of the MSVC sampler must draw a next quantile above 0.5. The actual target RNG stays untouched.
3. If the last real draft started one to six positions ago, rescore its unused rows on the CPU. Use the latest verified token as predecessor, then the selector's own guesses. Pad missing confidence values with zero. Ask the existing [width policy](../src/verify_policy.h) what it would schedule.
4. If it chooses width one, omit this draft and run one complete target row. No old proposal enters the verification batch. Otherwise compute a fresh draft and choose its width normally. Consecutive skips can only use the remaining rows of the last real draft.

The [draft stream](../src/dflash.cuh) advances the publication offset by value on the GPU before replaying the accepted-feature graph. This preserves ordering with already queued history writes and avoids mutating a host buffer during an asynchronous read. At a reply boundary the existing frontier handles the last unpublished feature.

### What replay predicted

The [replay](../benchmarks/v62-tails.csv) prices each width with that turn's [unprofiled v61 total time per round](../benchmarks/v61-rounds.csv). It subtracts 1.25 ms for each avoided draft. This is a sensitivity estimate. The [v61 Systems trace](../benchmarks/v62-draft.csv) contains 2,352 draft ranges totaling 3.535 s and 2,353 vocabulary launches including setup. The measured unprofiled proposer phase was about 3.33 s over 2,358 rounds. The price model cannot predict clock changes, memory traffic or the cost of individual content-dependent target rows.

| Agent replay, consecutive skips allowed | Draft passes avoided | Rounds | Accepted | Estimated round time |
| --- | ---: | ---: | ---: | ---: |
| v61 control | 0 | 2,358 | 2,156 | 23.714 s |
| Directly propose rescored old tokens | 2,277 | 3,029 | 1,485 | 25.745 s |
| Skip if the old rows suggest width one | 1,004 | 2,602 | 1,912 | 23.631 s |
| Also require low target mass | 627 | 2,472 | 2,042 | 23.440 s |
| Also guard on the next draw | 503 | 2,427 | 2,087 | 23.360 s |

Disallowing consecutive skips gave 415 skips and 23.396 s for the final rule. Both forms predicted zero skips on the fixed workload. The final rule is the only one implemented for live generation. All other policies stay in the offline replay.

## Why the live run used two more rounds

The separate [Nsight Systems run](../tools/session62.py) replayed the same four frozen turns with graph-node tracing and `--audit-draws`. Its outputs, task inputs, stops, widths, accepted lengths, rollbacks and expert and KV counters matched the unprofiled candidate. Its timings are diagnostic. It captured [1,919 draft ranges and 504 ordered position updates](../benchmarks/v62-ranges.csv) in 2,429 verification rounds. Six other single-row rounds occurred at the capped tail. The 504 offset kernels took a combined 0.777 ms on the GPU.

The CPU replay expected 503 skips in 2,427 rounds. To compare the decisions fairly, the [schedule audit](../benchmarks/v62-audit.csv) recomputes the forecast using the actual earlier boundaries and the same new anchor at each visited position. All 4,515 target mass records and feature hash fields matched the earlier audit. A capped last token without a computed feature uses the same sentinel in both runs. All 2,429 live decisions passed the in-engine replay, including each history advance and accepted length.

At 2,377 visited anchors, at least one of the seven draft confidences differed from the earlier audit. Within each turn, the median of the largest change per anchor ranged from 0.00216 to 0.00238. One later draft position moved by 0.7181. For the first proposal the maximum change across all turns was 0.01227. The exact numerical source of this sensitivity is unresolved. A [previous comparison](BATCH_COSTS.md#why-the-estimate-missed-a-round) observed a similar effect.

| Zero-based turn and anchor | Forecast → live width | Forecast → live committed | Observation |
| --- | ---: | ---: | --- |
| 0, 370 | 2 → 1 | 1 → 1 | Extra draft skip |
| 2, 312 | 2 → 1 | 2 → 1 | One more anchor to verify |
| 2, 983 | 2 → 1 | 2 → 1 | One more anchor to verify |
| 2, 1,073 | 1 → 1 | 1 → 1 | Agreement rose from one to two unused guesses |
| 3, 187 | 3 → 2 | 1 → 1 | The first guess already disagreed |

These are [all the differing decisions or match lengths](../benchmarks/v62-drift.csv). The two changed commitments explain the two additional rounds. Both unprofiled candidate runs produced exactly the same counts per turn.

## Remaining bottlenecks

The **1,833 width-one and width-two rounds** took a mean 15.330 s including their draft and other round work in the unprofiled trials. These rounds alone exceeded the 15.037 s budget. The [profiled launches](../benchmarks/v62-targets.csv) show 13.086 s of GPU kernel coverage for these two widths. The [exclusive time breakdown](../benchmarks/v62-verification.csv) counts simultaneous kernels once in a separate overlap category. The two largest individual contributions were the input products `jointPanel` (0.976 s) and `gdnInput` (0.941 s). The two gate kernels contributed another 1.569 s. Device expert copies took 0.615 s of kernel time, including 0.083 s concurrent with gate work.

For the next target test, prioritize width-one and width-two input and expert products, while measuring each full round and its acceptance. On fresh prefill, the [v61 shape report](../benchmarks/v61-shapes.csv) places about 77.8 s of summed GPU work in `zippedPrompt` and `staticPrompt`. The Q4_K and Q5_K broadcast experiment above did not improve either batch size. A new prefill design needs its own full empty-state comparison.

The candidate misses both prefill limits, both agent thresholds, and the fixed throughput and worst-reply floors. The separate near-250K ledger, rollout and hot-expert conversations remain held out for a candidate that passes the development checks. No server or default engine configuration changed.
