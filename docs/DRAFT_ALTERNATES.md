# Alternate DFlash choices within the existing verification budget

[Reproduction](../benchmarks/README.md#v144-alternate-draft-positions) · [Replay](../tools/side144.py) · [Rank extraction](../tests/proposal_replay.cpp) · [First-position experiment](FUSED_PANEL.md#would-a-second-draft-choice-help)

## v144 question

[Basalt PR 5325](https://github.com/jesdga95/basalt/pull/5325) explores checking a second candidate when a short verification window has a spare row. Its full-prefix attention, resident-expert and KV assumptions differ from Qraft's. We tested the idea with Qraft’s own proposal records and width prices. No third-party code, model output or timing result enters this experiment.

Our [v71 screen](FUSED_PANEL.md#would-a-second-draft-choice-help) found that expanding from width two to three to try a runner-up at position one cost more than the saved rounds. Here we hold the chosen width fixed. Widths one and two cannot hold both alternatives and their anchor. At widths three through eight, compare retaining the last linear proposal against using its row for a runner-up after any earlier prefix. This tests a different question from adding a row.

### Causal replay

The CPU replay reconstructs the proposal leader and runner-up at each of the seven masked positions, conditioned on the same greedy predecessors. The scheduler sees only the current proposals, their confidences, a copy of the sampler state and committed history. It never sees the target's next token. The trajectory advances after scoring each decision against the recorded target output, so later anchors and the running low-yield decision can differ. Each reply starts with an empty scheduler history.

For a window of width W, retain the anchor and W−2 greedy proposals. The remaining row could verify a sibling at any of those W−2 positions. A branch earns one extra committed token only if the leader prefix matched up to that position and the target chose that sibling. The sibling has no descendants. If the entire original linear draft would have matched, replacing the last proposal costs a token. The [tests](../tests/side144_case.py) compare the score against explicit paths for every combination of leader, sibling and other tokens through width eight.

| Policy | Rule |
| --- | --- |
| Control | Preserve the linear path |
| First only | Consider the runner-up only at the first position |
| Probability | Compare the joint prefix and runner-up probability with the probability of reaching the last leader |
| Preview | Weight the top two probability intervals by the current draw preview. Keep the original low-yield condition and 0.5 weight |
| Discount | As above, with each additional prefix position multiplying the sibling score by 0.9 |
| Force | Always replace the last row with the best preview-ranked sibling where legal |

First only, preview, discount and force apply the original square-root calibration to the probability of each candidate. For each policy except force, a tie retains the longer linear path. These are scheduling heuristics. Only the target is authoritative for the next token.

### Results

The control reproduced every recorded verification width count, skip count, reply length and accepted total for the fixed and agent workloads. The four review turns used 2,429 rounds to stream 4,511 visible token intervals. Of those rounds, 1,833 were width one or two. They cannot exchange an existing row. The six fixed replies used 507 rounds.

Use the [v142](../benchmarks/v142-rounds.csv) and [v143](../benchmarks/v143-rounds.csv) control starts with v131 settings in the same executable. Charge each width its original mean cost for that turn and start. Apply v71's 1.25 ms credit for bypassed drafts and preserve each control's total. Also record 0 and 1.5 ms credits. Branch repair, extra masking and scheduling are priced at zero. No live inference speedup can be inferred from this model.

| Policy | Review rounds | Siblings at all depths / deeper than first | Extra hits / lost final leaders | Review added ms, four controls | Fixed rounds | Fixed added ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 2,429 | 0 / 0 | 0 / 0 | 0 | 507 | 0 |
| First only | 2,429 | 2 / 0 | 1 / 0 | 0 | 507 | 0 |
| Probability | 2,431 | 10 / 5 | 2 / 2 | 13.24–13.37 | 508 | 14.74–14.83 |
| Preview | 2,429 | 2 / 0 | 1 / 0 | 0 | 508 | 14.74–14.83 |
| Discount | 2,429 | 2 / 0 | 1 / 0 | 0 | 507 | 0 |
| Force | 2,612 | 615 / 243 | 52 / 330 | 1,684.05–1,686.81 | 597 | 985.63–992.87 |

[Counts per turn and depth](../benchmarks/v144-sibling.csv) · [Prices for each independent control](../benchmarks/v144-sibling-cost.csv)

**Retain the linear schedule.** Even without charging any state repair, sibling choices did not reduce total rounds or modeled time in either workload. A recovered mismatch can change the next anchor without saving a round. A forced branch often discards a correct continuation. This screen concerns replacing a live proposal in Qraft's existing widths. A verifier with genuinely unused, low-cost rows would have different economics. Keep target sampling, attention state and rollback unchanged.
