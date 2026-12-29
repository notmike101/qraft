# Why the coding session commits fewer tokens per round

[Width data](../benchmarks/v91-widths.csv) · [Known-input trace](../benchmarks/v91-known.csv) · [Analysis](../tools/known91.py)

The frozen [v57 fixed and agent sessions](../benchmarks/v57-session-widths.csv) average **4.167 versus 1.876 visible intervals per verification round**. In v89 the gap is 4.191 versus 1.857. The mix of verification widths explains most of this difference as an accounting identity. It does not tell us what would happen if we forced the verifier to evaluate longer drafts.

## Separate frequency, yield and cost

For each width, count one correction position per round plus all accepted proposals. Subtract terminal EOS positions to obtain visible intervals. The first token of each reply starts the streaming clock. The [offline check](../tools/known91.py) verifies this relationship on every reply using the recorded stop conditions. Rates pool the intervals over first-to-last seconds.

| Version and case | Widths 1–2 | Width 8 | Positions per round before EOS | Visible intervals per round | Verify ms/round | Total ms/round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v57 fixed | 33.33% | 36.47% | 4.178 | 4.167 | 11.592 | 13.176 |
| v57 agent | 76.66% | 2.79% | 1.878 | 1.876 | 8.577 | 10.049 |
| v89 fixed | 32.94% | 36.49% | 4.203 | 4.191 | 11.705 | 13.290 |
| v89 agent | 75.46% | 3.13% | 1.858 | 1.857 | 8.446 | 9.621 |

For a width with frequency `p` and mean positions `y`, split the fixed minus agent difference in `p*y` into two terms. Multiply the frequency difference by average yield, then the yield difference by average frequency. Sum each term across the six widths. The identity is symmetric and exact before rounding.

- In v57 the 2.301-position gap splits into **2.094 from width frequency** and 0.207 from differences in yield within widths. Width eight alone occurs about 13 times as often in the fixed benchmark. When selected, it averages 7.108 positions fixed versus 6.388 on the review.
- In v89 the 2.345-position gap splits into **2.103 from width frequency** and 0.242 within widths. At width eight the review averages 6.303 positions and costs 19.447 ms, versus 7.146 and 17.878 ms fixed. The draft and history differ across these groups. The easy positions selected at width eight cannot predict the yield on a low-confidence round.
- Widths one and two consume an average 15.270 of the review's 23.370 streaming seconds. Saving the whole 8.333-second gap to 300 tok/s there alone requires a 54.6% reduction at unchanged round counts. The [prior draft skip](DRAFT_SKIPS.md) is a useful warning about acceptance metrics. Compared with v57 the v89 review spends less time per round and streams faster despite slightly fewer visible intervals per round.

## Where tool follow-ups wait

The [two v89 starts](../benchmarks/v89-waits.csv) ingest 600, 744 and 744 bulk rows, followed by the existing shorter final target path. The engine publishes state, temporarily disables the rollback journal and launches the width-eight graph without a vocabulary head. The last block retains the normal logits path. The following rates use 2,979 visible tokens over the three follow-ups.

| Review | Bulk input s | Total TTFT s | Follow-ups s | Actual tok/s | If bulk were free | If all TTFT were free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 4.932 | 5.003 | 19.909 | 149.63 | 198.91 | 199.86 |
| Second | 4.974 | 5.043 | 20.005 | 148.91 | 198.18 | 199.11 |

The last two columns are counterfactual bounds with streaming held fixed. Even eliminating **all** first-token waits would miss 200 tok/s in both runs. Reducing verification time helps both streaming and the follow-up rate.

[Partitioning the three Nsight Systems ranges](../benchmarks/v91-known.csv) gives 5.010 s in total. Intervals with just one kernel running include 641 ms in `tiledGate`, 583 ms in `panelDown`, 553 ms in `copyPlanes`, 516 ms in `coldGate` and 428 ms in `jointPanel`. Another 402 ms had concurrent kernels and 58 ms had none. For example, `copyPlanes` summed to 836 ms, so adding its whole duration to other kernels would double count overlap. The 261 explicit H2D copies move only 4,819,104 bytes of input records. Expert transfers also use kernels reading mapped backing memory. Explicit CUDA copy counts alone cannot measure that PCIe demand.

## Rechecking narrow targets after v112

[Target ranges](../benchmarks/v112-targets.csv) · [GPU activity](../benchmarks/v112-verification.csv) · [Reproduce the partition](../tools/sweep112.py)

The two profiled reviews each contain 944 width-one and 889 width-two rounds. The v112 change only affects fresh prefill. This gives us a second observation of the same verification path. Run `python tools/sweep112.py trace` to compare both traces. Each row below covers both widths, in seconds.

| Version | Target ranges | GPU busy | Inputs | Expert gates | Expert down | Vocabulary | copyPlanes | Concurrent kernels | Other kernels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v105 | 15.214 | 13.071 | 1.892 | 1.767 | 1.249 | 0.868 | 0.531 | 0.738 | 6.025 |
| v112 | 15.106 | 13.073 | 1.885 | 1.769 | 1.253 | 0.868 | 0.532 | 0.736 | 6.030 |

Columns after GPU busy partition that time. Each named group counts intervals when only one kernel was running. Overlapping kernel intervals count once under concurrency. Inputs combine `narrowInput`, `subwarpInput` and `jointPanel`. Gates combine `singleGate`, `tiledGate` and `coldGate`. Down includes `jointDown` at width one and `panelDown` plus `weighted` at width two. The v117 audit corrected an earlier grouping that included the residual mixer's `teamDown` at width one. The source intervals and GPU totals are unchanged. Vocabulary covers `signedHead` and `tileHead`. Background transfers may overlap any group. In particular, `copyPlanes` excludes transfers through other kernels. Treat the larger host-side target ranges as instrumented timings.

Even halving all four named matrix groups would account for only 2.89 s at these call counts. That leaves a substantial gap to the roughly 8.28 s needed on the unprofiled review. To get further, test reductions in verification **rounds** alongside kernel changes. Record the incremental draft and target times, proposal position, correction and rollback costs. Reject predictions that require seeing the future answer. Keep the first-token waits for known tool results separate.

## Decision

Keep the current target sampler, skip rule and verification policy. Prioritize changes that reduce weight visits per committed token in both narrow verification and the width-eight known-input graph. Measure work per width, cache fills, rejected tokens and total time including draft and rollback. Test tool-input changes separately from generation. A scheduling change needs a live comparison using information available before the draw, with the same seeds and identical target IDs.

## v115 reusing unused draft positions

[Replay](../tools/reuse115.py) · [Counts by turn](../benchmarks/v115-suffix.csv) · [Cost estimates for all eight starts](../benchmarks/v115-prices.csv) · [Instructions](../benchmarks/README.md#v115-draft-reuse)

The [original scalar skip](DRAFT_SKIPS.md) estimates whether an old draft warrants another proposal. When the estimate is poor, the engine can run one full target position without calling the draft model again. The v115 question was whether the opposite case could help. When every earlier draft prediction up to the newly committed anchor matched, could we reuse the remaining positions to save a draft pass?

The replay keeps the original scalar skip, low-yield condition, token cap and draw preview. It resets at each reply. A draft can supply unused positions only when one to six tokens have elapsed and all predictions through the current anchor match the committed prefix. The ranker conditions on that anchor, then on its own predictions. The width must fit the leftover slots and be at least two. Only after selecting a width does the replay reveal acceptance through the first rejection. Policy decisions never use future replies or benchmark prices.

The review proposal audit matched the v114 sampler audit byte for byte. The control reproduced all 2,429 live widths or skips and retained counts, plus the per-turn width, proposal acceptance and skip totals on both tasks. For each workload we priced each turn independently against all four v114 starts, using their observed total time per width. We first restore skipped draft costs to the width-one price, then subtract a credit per simulated skip. These estimates omit any extra ranking work. New schedules can change later draft scores and cache costs.

| Review rule | Verification rounds | Scalar skips | Reused batches | Accepted / proposed from old draft | Estimated extra time at 1.25 ms credit | Extra time at 1.50 ms credit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 2,429 | 504 | 0 | — | 0 | 0 |
| At most one reuse per fresh draft | 2,471 | 516 | 196 | 174 / 307 | 101–102 ms | 47–49 ms |
| Reuse again while aligned | 2,476 | 516 | 210 | 185 / 323 | 119–121 ms | 62–64 ms |
| Reuse only at width two | 2,468 | 519 | 155 | 84 / 155 | 90–92 ms | 46–48 ms |

The first two policies each reused two fixed batches and accepted all seven proposals, saving an estimated 3.7–3.9 ms across six replies at the nominal credit. Restricting reuse to width two made no change there. An initial checker assumed zero fixed reuse because the live control skipped no drafts. Reuse above width one has a different condition. Replacing that assumption with per-width and prefix checks left both exported tables byte-identical.

**Reject these proposals for live integration.** Reusing the tail reduced draft work while adding 39–47 target rounds on the review. Even the largest credit left all four review estimates worse for every policy. Preserve the existing sampler, verification and rollback behavior. Reducing the cost of narrow target work remains more promising.

## v117 narrow verification costs

[Reproduce offline](../tools/width117.py) using the [v105](../benchmarks/v105-verification.csv), [v112](../benchmarks/v112-verification.csv), [v114](../benchmarks/v114-verification.csv) and [v117](../benchmarks/v117-verification.csv) review captures. All four ran the same generation schedule, with 944 scalar and 889 two-position rounds each. They differ in prefill. The analysis checks call counts and reconciles every exclusive kernel interval plus concurrent activity against the target timeline.

The table compares **observed** widths. The draft, context position, route union and fill demand can differ between buckets. These contrasts cannot predict the result of forcing an extra proposal on any particular scalar round. Each number is the median of four per-capture averages or paired differences. Times are microseconds per round.

| Exclusive work | One row | Two rows | Difference | Range of differences |
| --- | ---: | ---: | ---: | ---: |
| Expert gate and up | 751.6 | 1,190.3 | +438.5 | 438.3 to 439.2 |
| Expert down and weighted sum | 571.5 | 802.8 | +231.6 | 230.8 to 232.9 |
| Residual mixer and normalization | 1,149.1 | 1,390.2 | +241.9 | 237.2 to 243.5 |
| Input projections | 968.6 | 1,097.5 | +128.3 | 125.8 to 132.0 |
| Expert plane copies | 264.5 | 317.1 | +53.0 | 52.5 to 53.4 |
| Vocabulary | 468.9 | 478.9 | +9.9 | 7.3 to 11.5 |
| Concurrent kernels counted once | 312.3 | 497.7 | +185.7 | 184.7 to 187.0 |
| **Total GPU busy, all groups** | **6,351.7** | **7,963.6** | **+1,612.8** | **1,609.6 to 1,615.1** |

The two expert groups account for about 42% of the difference. Summed gate time increases by about 870 µs, double its exclusive increase. Keep the concurrent cold path in measurements. The two-row path pays for a separate weighted sum, while scalar `jointDown` includes it. A future matched probe should replay the same inputs, gains, actual resident and missing expert lists and route intersections. Test whether the two-row path can consume down results directly without sacrificing panel reuse. Require bitwise equality for all eight experts, shared contribution, reduction tree and final bytes. Price the cold branch and full graph, then measure unprofiled committed-token speed. The arithmetic difference alone offers much less than the 8 s needed on review.

[Basalt PR 187](https://github.com/jesdga95/basalt/pull/187) describes a proposal from xyehya to prefetch the next layer's FFN weights into L2 while waiting for CPU workers. The PR reports mixed decode results on a different GPU and model format. Qraft's [v117 verification spans](../benchmarks/v117-targets.csv) contain 20.194 s of busy kernels in 20.339 s. Only 0.145 s inside those spans lacks a running kernel, and some gaps may include transfers. This limits the scope for using idle time alone. It does not bound prefetch concurrent with computation. Defer speculative cache traffic until a trace demonstrates spare bandwidth at a suitable producer and a later consumer with exposed load stalls. No external code was imported.

## v150 what can width selection save?

Can a better width selector alone close the measured review gap? Use the four independent review starts and four fixed starts in [v149](SIGNED_PROMPT.md#v149-matched-requests). The review commits 4,511 first-to-last intervals over 2,429 rounds, or 1.86 per round. Fixed commits 2,125 over 507, or 4.19. At 300 tok/s, review streaming has **15.037 s** available. The signed runs spent 20.487 s on verification alone on average, plus 2.704 s drafting.

### Offline cost experiment

The [analysis](../tools/frontier150.py) replays the private post-turn match lengths. The review uses the v149 draw audit. Fixed uses the earlier v62 fixed audit with matched IDs. Each reply must reconstruct the recorded width histogram, accepted counts by width, skip count, cap and EOS accounting. It checks the sum of measured round times against all five recorded phases before pricing alternatives. The [tests](../tests/frontier150_case.py) also compare the recurrence with exhaustive search on short sequences.

For each anchor, try widths 1, 2, 3, 4, 6 and 8. Charge the observed mean time for that width in that turn and start. Advance by at most the width, the matched length plus one, and the remaining positions. Restrict dispatch to one row when fewer than eight positions fit in the cap. Compute minimum suffix cost backwards with zero terminal cost. In the first model, allow the observed scalar skip price whenever it is cheaper. Fixed has no such skips. In the second, discard all costs except the measured verification interval at each width. Both models give the selector knowledge of future matches that a live scheduler cannot have. Save only [turn aggregates](../benchmarks/v150-frontier.csv).

| Across four starts per task | Fixed | Review |
| --- | ---: | ---: |
| Actual round time, s | 6.703–6.736 | 23.306–23.342 |
| Hindsight at observed prices, s | 5.751–5.780 | 18.482–18.511 |
| Hindsight with only verification charged, s | 5.074–5.100 | 16.867–16.901 |
| Rounds observed → modeled | 507 → 430 | 2,429 → 1,987 |
| Streaming budget, s | 6.725 | 15.037 |

**Decision.** Even the second model exceeds the review budget by 1.83–1.86 s. It assumes the same predictions and per-width prices after changing the schedule. Real changes to cache state, rollback, context and launch overlap could change those costs. Round sums and first-to-last intervals have slightly different boundaries. These estimates are neither measured throughput nor a hardware limit. Keep the causal scheduler. Prioritize cheaper target verification and stronger drafts over another width threshold sweep.

[Widths one and two](../benchmarks/v149-targets.csv) accounted for 944 and 889 rounds, with 6.008 and 7.085 s of busy GPU time in the profile. A 10% reduction would be worth up to 1.31 s if fully exposed. Protect the existing shared expert reads, then remeasure target time, useful commits, waits and whole turns. Never use the audit to choose live proposals.

[Reproduction](../benchmarks/README.md#v150-offline-width-costs)
