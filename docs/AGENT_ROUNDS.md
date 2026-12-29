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
| v105 | 15.214 | 13.071 | 1.892 | 1.767 | 1.347 | 0.868 | 0.531 | 0.738 | 5.928 |
| v112 | 15.106 | 13.073 | 1.885 | 1.769 | 1.350 | 0.868 | 0.532 | 0.736 | 5.932 |

Columns after GPU busy partition that time. Each named group counts intervals when only one kernel was running. Overlapping kernel intervals count once under concurrency. Inputs combine `narrowInput`, `subwarpInput` and `jointPanel`. Gates combine `singleGate`, `tiledGate` and `coldGate`. Down includes `teamDown` and `panelDown`. Vocabulary covers `signedHead` and `tileHead`. Background transfers may overlap any group. In particular, `copyPlanes` excludes transfers through other kernels. Treat the larger host-side target ranges as instrumented timings.

Even halving all four named matrix groups would account for only 2.94 s at these call counts. That leaves a substantial gap to the roughly 8.28 s needed on the unprofiled review. To get further, test reductions in verification **rounds** alongside kernel changes. Record the incremental draft and target times, proposal position, correction and rollback costs. Reject predictions that require seeing the future answer. Keep the first-token waits for known tool results separate.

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
