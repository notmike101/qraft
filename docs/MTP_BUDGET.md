# What could a serial multi-token predictor afford?

[Earlier draft work](DRAFT_SKIPS.md) · [The native prototype](../src/mtp.cuh) · [Calculation](../tools/mtp76.py) · [All budgets](../benchmarks/v76-mtp.csv)

The fast verifier uses DFlash2. Qraft's separate native MTP prototype uses the checkpoint's prediction block 40. Each proposed token calls the predictor, including a full vocabulary projection. After verification the prototype can replay target work on rejection, then advances the prediction state for the committed sequence. That cost matters as much as the match rate. The published comparison here uses measured target costs to screen possible designs. It does not time native MTP or change the proposer.

## Method

Use the six-chunk arms of the [v74 trials](../benchmarks/v74-trials.csv) and the shorter residual lifetime arms of the [v76 trials](../benchmarks/v76-trials.csv). Use [v74](../benchmarks/v74-rounds.csv) and [v76](../benchmarks/v76-rounds.csv) target verification prices at each width, computed separately for every turn. Each arm includes two complete reviews and two fixed sessions.

1. Count required target decisions in each reply as visible tokens minus one plus EOS. The first visible token is already available when streaming starts. A sampled EOS still requires a decision. Check these counts against rounds plus accepted tokens.
2. For each width, weight the per-turn mean verification time by the corresponding target decision count. This gives a constant round price for a hypothetical single-width schedule. Ignore rounding up to whole rounds at the ends of replies. Few rounds at a given width make some prices uncertain. Changing width or routing can change the actual cost.
3. Compute a streaming budget for 4,511 intervals at 300 tok/s on the review, or 2,125 at 316 tok/s on the fixed sessions. For the separate follow-up goal use 2,979 tokens at 200 tok/s and subtract the actual first-token waits on turns two through four. The follow-up and review budgets overlap.
4. Let `B` be the remaining milliseconds per required target decision, `T` the measured verification time for width `w`, and `w−1` the number of proposals. With perfect matching the largest total allowance per proposal is `(wB−T)/(w−1)`. This allowance must pay for proposal work, state, sampling, rollback, result publication and other time outside verification.
5. For sensitivity, charge each serial step the measured width-one target vocabulary projection time from the separate [v74](../benchmarks/v74-verification.csv) or [v76](../benchmarks/v76-verification.csv) trace. This is an optimistic reference for a full output matvec. The prototype uses a different dispatch. If every remaining operation were free, the required fraction of accepted proposals would be `((T+(w−1)H)/B−1)/(w−1)`, where `H` is the reference matvec cost. A fraction above one cannot work under these assumptions.

This calculation never reads token identities, future responses or unpublished inputs. It makes no scheduling decisions. A real policy can mix widths. A low-width choice can still be useful on individual hard anchors, even if using it everywhere would miss the overall budget.

## Results across four independent reviews

The reference output projection took 0.469–0.470 ms per call. Ranges cover both v74 and both v76 experimental starts. Each row assumes that width for the entire review and a 300 tok/s streaming target.

| Verification width | Target ms/round | Total allowance ms/proposal | Left after output projection ms/proposal | Required proposal matches, charging only the head |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 8.096–8.136 | −1.474 to −1.434 | −1.943 to −1.904 | 157.1–158.3% |
| 3 | 9.651–9.700 | 0.147–0.171 | −0.323 to −0.297 | 108.9–109.7% |
| 4 | 11.288–11.356 | 0.656–0.679 | 0.187–0.209 | 93.7–94.4% |
| 6 | 13.954–14.066 | 1.184–1.207 | 0.714–0.737 | 77.9–78.6% |
| 8 | 17.730–17.889 | 1.251–1.274 | 0.782–0.805 | 75.8–76.5% |

At width two, even two committed tokens every time leave too little time for the target. At width three the target alone can fit, but two serial output projections at the measured reference cost exceed the remaining budget. At width four the predictor would have roughly 0.2 ms per proposal for everything after the vocabulary projection **at perfect acceptance**. With only the head charged, three proposals would need to yield roughly 2.82 matches per round. Follow-ups at 200 tok/s allow 0.230–0.258 ms after the head and require 92.2–93.1% matches. Fixed streaming at 316 tok/s allows 0.260–0.299 ms after the head and requires 90.5–91.8% matches. The separate 300 tok/s per-reply requirement still applies.

The native prototype accepts depths one through four. The optimized verifier has measured prices for widths 1, 2, 3, 4, 6 and 8. There is no width-five measurement to support a cost estimate for four serial predictions. Widths six and eight illustrate the incentive for a different proposal architecture. They exceed the prototype's depth limit.

**Decision.** A direct switch to one serial MTP prediction per round would need a substantially faster two-row verifier to reach the review target on its own. An isolated block 40 test should measure time including the full vocabulary head, cache maintenance, state restore, extra prefill, memory and the actual accepted prefix. Compare against DFlash2 by committed token time. Another candidate is a shared prediction step for multiple positions. Neither design can use knowledge of future draws or change target sampling, EOS or state rollback to qualify.
