# Faster fresh prefill and long coding sessions

## Restart objective

Qualify one reproducible Qraft long-context prefill milestone on the RTX 3090 with Qwen4-35B-A3B UD-Q4_K_XL. Freeze one configuration by 02:52 Central on 30 December 2026. Reserve the last two hours for independent qualification, publication and shutdown. **Stop and pause the goal at 04:52 Central on 30 December 2026 (10:52 UTC), even if incomplete.** Leave all benchmark processes stopped.

Require mean fresh prefill from empty state at most 118 s for 150,000 tokens and 155 s for the frozen 192,574-token opening. Require fixed pooled generation at least 316 tok/s and every one of 12 replies at least 300 before rounding. Require at least 190 tok/s pooled on the 4,515-token four-turn coding review and 148 on follow-ups including first-token waits. Keep generation within 2% of matched v147 or better, with no material regression against v57. Stretch tonight to 115/150 s and 195/150 tok/s.

Use unprofiled independent starts in both orders. Preserve historical sampling, all inputs, routing, model precision, recurrent and attention state, IDs, bytes, stops, context, rollback and the 640 MiB free-VRAM guard. Report failures, paired differences, variability, clocks, energy, load, tokenization, prefill, TTFT, generation and wall time. Test independent coding tasks separately from replay and check near-250K ledger, rollout and hot as time permits. Use standalone benchmarks only. Keep main's newer sampler separate.

Retain qualified ba2c2ac (v57), v4-slim rollback and the v147 eight-chunk control. Commit each turn and push verified work through the bot. Tag each research version. Apply AGENTS.md before releasing. If broader qualification is incomplete, label any warranted preview and list the gaps. If the gates fail, publish evidence only. Longer-term targets remain 100/135 s prefill (stretch 78/105), 300/200 tok/s review and follow-ups, with gains on at least two near-capacity sessions.

## Resume here

**Next action on restart.** The Dec 30 milestone is closed for this time box. The [frozen v223 measurements](../benchmarks/v223-trials.csv) passed the six timing gates with 116.728/154.445 s prefill, 317.766 pooled and 301.403 minimum fixed, and 194.003/149.777 review and follow-ups. Keep this an [opt-in preview](JOINED_DRAFT.md) and retain v57 and v4-slim. No automatic continuation after 04:52 Central. On explicit resumption, follow the [prioritized backlog](OPTIMIZATION_ROADMAP.md#priorities-after-v223). Recheck the narrow margins, then pursue stronger causal proposals and cheaper narrow verification. The original 100/135 s and 300/200 tok/s goals remain open.

[v222](TAIL_SWEEP.md) missed one fixed reply at 299.265 tok/s. [v221](QUALIFICATION.md) missed the review prefill mean at 155.592 s. Keep all starts and exclusions. Use `python tools/decision221.py --join` and `python tools/join223.py` to inspect qualification.

[v220](../benchmarks/v220-trials.csv) passed the six overnight timing gates in development. [Draft input reuse](STAGED_DRAFT.md) reached 116.778/153.772 s prefill, 318.416 fixed with all 12 at least 301.407 tok/s, and 194.109/149.879 review and follow-ups. Run `python tools/goal_budget.py --latest`, `python tools/impact218.py 220` and `python tools/decode220.py`. The subsequent independent qualification missed the review threshold.

[v219](../benchmarks/v219-trials.csv) completed all eight starts. [Prefill and process time improved in both orders](COMBINED_RECURRENT.md#v219-compact-attention-and-projection-reuse). Mean prefill reached 117.796 and 154.463 s. Both fixed speed gates failed. Keep it experimental. No release. Run `python tools/impact218.py 219` and `python tools/goal_budget.py --latest`.

[v218](../benchmarks/v218-trials.csv) completed all eight starts. [The combined path](COMBINED_RECURRENT.md#matched-requests) missed fixed prefill and one reply. Review prefill saved 6.125 s then lost 0.600 s. No release. Run `python tools/goal_budget.py --latest` for the Dec 30 screen and `python tools/impact218.py` for timing and thermal evidence.

[v216 and v217](LANE_DELTA.md#v216-recurrent-block-sizes) passed exact replay on two successive chunks. Packed 64 saved 7.05% on the recurrent step versus ordinary 128. Its estimated 0.51 s review opportunity is too small for a standalone integration. Reject the eight-lane readers. Run `python tools/block216.py`, `python tools/eight217.py` and `python tools/delta_cost216.py`.

[v214 and v215](NARROW_DECISIONS.md) finished the narrow-read and draft screens. The same layer sees at least 980 MB of other input weights before reuse in adjacent narrow rounds. Additional learned scalar skips cost an estimated 183–196 ms on review. Keep the scheduler unchanged.

[v213](PREFILL_HEAT.md#v213-pricing-two-dimensional-warp-groups) deferred both two-dimensional layouts after pricing conversion, staging, synchronization and tail work. Verify with `python tools/budget213.py`.

[v210–v212](PREFILL_HEAT.md) finished four fresh, exact reviews and two Q8 replay experiments. The added waits saved 0.529 and 0.621 s of prefill at about 89.6 s extra session cost. Reject deliberate waiting. Weight sharing across four disjoint input groups nearly doubled projection time. Six or twelve warps per input group reduced L2 reads but lost to four. Keep all settings unchanged. Run `python tools/heat210.py` and `python tools/carry203.py 211` and `212`. The latest matched configuration comparison remains [v209](../benchmarks/v209-trials.csv).

[v208 and v209](PAIRED_STAGE.md) completed combined replay, full Nsight Systems validation and [all eight clean starts](../benchmarks/v209-trials.csv). Fixed prefill saved 0.704 and 0.208 s. The review saved 3.591 s then regressed 0.996 s. Fixed candidate throughput was 314.910 tok/s with 10/12 ≥300. Keep paired experts opt-in. No promotion or release. Use `python tools/trials209.py`, `python tools/clock209.py` and `python tools/impact209.py`.

[v206 and v207](Q6_PAIRS.md) completed PC profiling and two independent replay sweeps. Arm 2 reduced complete routed strip time by a median 1.545% and won all 60 pooled cases, with three regressions in 120 order splits. The estimated saving of 0.373–0.406 s over the two review traces is unverified at request level.

[v202–v205](Q8_LOOP.md) completed instruction sampling and the two Q8 loop screens. Reject carrying operands and the longer loops. A separate four-start retest of v204 arm 3 predicted a 0.232–0.279 s regression on the three products. Preserve all timing orders and both v202 captures. No production change.

[v201 live reviews](LIVE_PHASE.md#clean-agent-runs) are complete. Blend saved 187 and 176 ms on follow-ups versus control and preserved exact output. Keep it experimental. [Two fixed starts](LIVE_PHASE.md#fixed-path-check-and-decision) passed every per-reply check but pooled 315.241 tok/s. No release. Preserve all eleven starts. Run `python tools/report201.py` and `python tools/fixed201.py`. Do not attribute the fixed shortfall to an agent-only option. Resolve it against matched controls before promotion.

[v199 and v200](GATE_INPUTS.md#lookup-cost) completed GPU lookup replay. Reject the late read. The early read preserved 8,256 fills and added a median 0.169 ms versus row aging. This is lookup-only evidence. No new request speed or release. Continue prioritizing changes to large Q8 and routed products that can affect several seconds of prefill.

The [v197 CUDA screen](GATE_INPUTS.md#matched-strips) passed parity. Keep the two-stage permutation for a larger combined experiment. Its modeled review saving was only 91–95 ms against a 1.115 s historical sample deviation. One stage regressed in one order. v198 lowered requested bytes in replay but increased early misses. No new request results or release. The 150K and 192K prefill objectives remain open.

[v194–195](DOWN_ADDRESS.md#unprofiled-comparisons) finished both traces and both seeds. Preparing route addresses failed, including 80 losses for the compact representation. [v196](DOWN_ADDRESS.md#v196-expert-transfer-overlap) measured about 1.06 s of cold-branch delay on the three tool inputs and 1.21 s on multi-position verification. Keep eviction tests separate. Retain v147 as the control and v57 qualified. No release.

All eight [v192 trials](../benchmarks/v192-trials.csv) are complete. Keep v147 as development control and v57 qualified. Review prefill regressed by 1.025 s in reverse order and neither workload improved pooled generation. No release. The [v193 audit](PREFILL_REUSE.md#v193-compiler-exposure) found only one affected kernel active during the sweeps. Keep the split build and use fresh labels for new experiments.

[The v183–186 gate tests](GATE_REUSE.md) are complete. Sharing decoded weights, reading inputs early and temporarily expanding the three busiest experts all failed to shorten complete routed work reliably. Keep all six designs out of the engine. No release. The v179 request gates remain open.

The [v180 traces and v181 gate tests](VERIFICATION_TRACES.md) are complete. Keep all 12 unprofiled replies and both prefill orders. Width-eight striping priced at only 0.99–1.80 ms of the 7.41–14.86 ms needed on reply two. Keep the replay isolated. Neither this estimate nor the Q8 cost model qualifies for release.

The [v179 trials](../benchmarks/v179-trials.csv) are complete. The reverse review lost 0.039 s of prefill. Review streaming was 192.982 tok/s and fixed pooled 313.359 with nine of 12 at 300 or higher. Keep four-stage signed folding opt-in, v147 as prefill control and v57 qualified. The [v176 mixer](FOLDED_MIXER.md#v176-loading-residuals-before-the-barrier) lost all comparisons. The [v177 and v178 replays](SIGNED_PROMPT.md#v177-and-v178-combining-signed-conversion-with-folding) justified the integrated test. The [large projections and their input packs](../benchmarks/v179-packs.csv) saved only 0.121 s of sole-kernel time in the profile pair. Require a larger reduction in product or routing work before revisiting pack order.

The [v173 best case](WEIGHT_AND_GRID.md#v173-prepared-q6_k-products) saved 1.43% median strip time with all offset planes prepared outside timing. [v174](WEIGHT_AND_GRID.md#v174-bounded-q6_k-cache) lost with four and fifteen planes, even excluding setup in the balanced trace. [v175](FOLDED_MIXER.md#v175-doubling-the-mixer-tile) lost all 48 mixer comparisons. Keep compact weights and the current grid. The [v170 gate loads](NARROW_INPUTS.md#v170-expert-gate-and-up-projections) and [v171 row packing](PROJECTION_ISSUE.md#v171-packing-four-output-rows-together) also lost. No request or release changed.

The [v169 trials](../benchmarks/v169-trials.csv) are complete. Signed prefill with streaming verification regressed in the reverse fixed pair and missed 316 tok/s pooled despite all 12 replies clearing 300. The [v165 and v166 wide prompt hints](PROJECTION_ISSUE.md#v165-and-v166-packed-code-loads) lost every comparison. [v167](SIGNED_PROMPT.md#v167-loop-unrolling) ruled out smaller loop unrolls and found identical code for four and eight. [v168](PREFILL_GRAPHS.md#v168-graph-setup-for-remainder-windows) found only 21 ms of exposed idle time around six-chunk graph setup. Keep graph removal for a memory constraint.

Fresh prefill remains the largest gap in seconds. Keep [v147](EIGHT_CHUNKS.md#matched-requests) as the development control. Return to the [three large Q8 products](../benchmarks/v169-products.csv) with a reduction in arithmetic or operand traffic that preserves the rounded FP32 products. Keep the [v150 width finding](AGENT_ROUNDS.md#v150-what-can-width-selection-save) and [prioritized backlog](OPTIMIZATION_ROADMAP.md#next-projection-experiment) in view. The [qualified v57 release](https://github.com/notmike101/qraft/releases/tag/v0.57.0) remains the stable fallback alongside v4-slim. Follow the [release criteria](../AGENTS.md#github-releases) for measured improvements.

Print the reusable objective and both orders from the current paired CSV with `python tools/goal_budget.py --restart`. Use `--latest` for the most recent completed pairs. Update this checkpoint and the reporting script together after the next decision. Revisit earlier investigations only when new evidence changes their premises.

1. Use [v147 settings](../tools/trials147.py) from the [paired launcher](../tools/paired99.ps1). This adds `--eight-chunks` to v131 paired values. Keep six chunks, split tails, all eight expert ranks and unmodified sampling. Preserve v131, v117 and v105 as earlier comparisons. Keep v57 and v4-slim available for rollback.
2. Recover **16.87 s fixed and 18.76 s review**. The three largest [Q8 products](../benchmarks/v147-products.csv) consumed 49.31 summed seconds. [Exclusive gate and down](../benchmarks/v147-timeline.csv) took 22.45 and 16.31 s. Only 1.014 s of H2D lay outside kernels. Avoid adding overlapping budgets. The [v124–125 probes](LIVE_GATE.md) closed the shorter gate lifetime and cooperative scale experiments.
3. Keep `--signed-prompt`, `--quad-values`, `--bounded-values` and `--prompt-filter` off in the development control. The v137 and v148 compact attention studies both lost process time in the reverse review. Preserve the [rounded product constraint](PROJECTION_ISSUE.md) for large Q8 work.
4. Review reached 193.66 tok/s and follow-ups 149.74 in v147. Reduce 9.590 ms per round toward 6.190 at 2,429 rounds or commit more correct tokens for similar cost. [Widths one and two](../benchmarks/v131-targets.csv) occupied 13.07 GPU seconds. Preserve [shared routes](EXPERT_INTERSECTIONS.md#v129-verification-with-resident-experts). The [v128 retention policy](EXPERT_INTERSECTIONS.md#matched-reviews) reduced requested expert bytes by 6.51% but needs a separate interaction test on v131, including fixed. Measure useful tokens per second including verification and rollback. Keep the scheduler after the [failed reuse study](AGENT_ROUNDS.md#v115-reusing-unused-draft-positions).
5. Require all gates below in a single build. Freeze it before independent validation, including previously unseen code investigation, multi-file edits, debugging, tool use and long reasoning. Report task correctness separately from replay parity. Keep experiments opt-in and defer serving until the performance work warrants it.

## What counts as a win

| Single-user metric | v57 measured | Qualification | Stretch |
| --- | ---: | ---: | ---: |
| 150,000-token fresh prefill | 155.85 s | ≤100 s | 78 s |
| 192,574-token fresh prefill | 209.55 s | ≤135 s | 105 s |
| Four-turn cache review, visible generation | 186.73 tok/s | ≥300 tok/s | 316.32 tok/s |
| Three follow-ups, including first-token waits | 143.76 tok/s | ≥200 tok/s | Reduce median and worst TTFT further |
| Fixed 150K generation, pooled | 316.32 tok/s | ≥316 tok/s | Improve on v57 |
| Slowest fixed reply | 300.95 tok/s | ≥300 tok/s on all 12 | Increase the minimum margin |

### Current development gaps

The [v169 signed combination](SIGNED_PROMPT.md#v169-matched-requests) needs 18.459 s less fixed prefill and 19.461 s less review prefill. Fixed pooled 314.590 tok/s despite a minimum of 300.577. At 193.419 tok/s the review needs 8.286 s less streaming time. Follow-ups at 149.454 need 5.038 s less including waits. Those intervals overlap. At 2,429 rounds, mean time per round must fall from 9.602 to 6.190 ms.

The [v162 combination](TEN_CHUNKS.md#v162-matched-requests) needs 16.622 s less fixed prefill and 18.099 s less review prefill. Fixed pooled 316.355 tok/s with 11/12 above 300. The review at 193.832 needs 8.236 s less streaming time. Follow-ups at 149.938 need 4.973 s less including waits. Those intervals overlap. At the same 2,429 rounds, time per round must fall from 9.581 to 6.190 ms.

The [v161 generation test](NARROW_INPUTS.md#v161-matched-requests) needs 17.634 s less fixed prefill and 19.098 s less review prefill. Fixed generation passed both timing checks with 317.138 tok/s pooled and a 301.778 minimum. The review at 193.941 tok/s needs 8.223 s less streaming time and follow-ups at 150.068 need 4.956 s less time including waits. Those intervals overlap. At 2,429 rounds the streaming budget needs 6.190 ms per round against the observed 9.576 ms.

The [v154 ten-chunk comparison](TEN_CHUNKS.md#v154-matched-requests) needs 17.402 s less fixed prefill and 18.385 s less review prefill. Fixed pooled throughput reached 316.980 tok/s with a 299.148463 minimum. Review at 193.435 and follow-ups at 149.660 need 8.284 s and 5.010 s less time in overlapping intervals. The candidate requires a different generation path or other measured improvement before reconsideration. Neither placement replay nor scale counting changes these scores.

The [v149 signed Q8 comparison](SIGNED_PROMPT.md#v149-matched-requests) needs 16.917 s less fixed prefill and 17.872 s less review prefill. The candidate achieved 317.010 tok/s fixed, 11 of 12 replies at 300 or higher, 193.408 review and 149.592 follow-ups. The latter two need 8.287 and 5.019 s removed from overlapping intervals. [V150](AGENT_ROUNDS.md#v150-what-can-width-selection-save) priced verification alone at 16.867–16.901 s even with hindsight, above the 15.037 s review streaming budget. This is a cost estimate only.

The [v148 combination](COMPACT_ATTENTION.md#v148-matched-requests) still needs 16.300 s less fixed prefill and 17.618 s less review prefill. It reached 316.937 tok/s fixed with a minimum of 301.763, 193.530 on review and 149.818 on follow-ups. The last two need 8.272 and 4.989 s removed from overlapping intervals. The next comparison isolated signed conversion on v147.

The [v147 development control](EIGHT_CHUNKS.md#matched-requests) needs 16.866 s less fixed prefill and 18.765 s less review prefill. The two starts took 116.889 and 116.842 s fixed, 152.120 and 155.410 s review. Review streaming at 193.660 tok/s needs 8.257 s less time. Follow-ups at 149.741 tok/s need 4.999 s less time including waits. These savings overlap. Fixed pooled speed was 317.326 tok/s with a minimum of 300.906 across all 12 replies. Full qualification is open.

The [v143 combination](COMBINED_PREFILL.md#decision) still needs 15.934 s less fixed prefill and 17.666 s less review prefill. Fixed pooled speed was 317.438 tok/s with 11 of 12 replies at 300 or higher. At 193.491 tok/s on the review and 149.599 tok/s on follow-ups, the overlapping time gaps are 8.277 and 5.018 s. That comparison used v131 settings and three switches in the v142 executable. No new default is qualified.

The [v142 candidate](SIGNED_PROMPT.md#matched-requests) still needs 17.164 s less fixed prefill and 18.336 s less review prefill. At 193.521 tok/s review and 149.588 tok/s including follow-up waits, the overlapping time gaps are 8.274 s and 5.020 s. Fixed pooled speed was 316.737 tok/s but seed 17 reached 299.329 in the first candidate start. All four pairs improved prefill, TTFT and process time. [Clock variation](SIGNED_PROMPT.md#how-much-did-clocks-matter) limits the inference from the largest gain. Both arms remain in the full budget report.

The [v137 candidate](COMPACT_ATTENTION.md#matched-requests) still needs 16.667 s less fixed prefill and 18.290 s less review prefill. Its 193.606 tok/s review and 149.712 tok/s follow-ups need 8.263 s and 5.003 s respectively removed from overlapping intervals. Fixed throughput reached 316.818 tok/s with all 12 replies above 300. Keep the historical v131 gaps below as the six-chunk reference. The full budget report retains both v137 arms.

[Paired attention values](VALUE_PAIRS.md#matched-requests) improved prefill, TTFT and whole processes in all four same-binary pairs. The review saving ranged from 2.137 to 5.537 s. Both settings reproduced all frozen outputs. The two streaming time budgets overlap. Run `python tools/goal_budget.py` for both historical arms.

| Metric | v117 settings in v131 | With paired values | Remaining candidate gap |
| --- | ---: | ---: | ---: |
| 150K prefill | 119.166 s | 117.544 s | 17.544 s |
| Review prefill | 158.085 s | 154.249 s | 19.249 s |
| Review streaming | 193.335 tok/s | 193.365 tok/s | 8.292 s of streaming |
| Follow-ups | 149.637 tok/s | 149.646 tok/s | 5.012 s including waits |
| Fixed pooled | 317.441 tok/s | 317.365 tok/s | Passed |
| Fixed minimum | 301.445 tok/s | 302.068 tok/s | All 12 passed |

The [v121 gate](TRIPLE_GATE.md#v121-paired-requests) favored whichever process ran first. The [v117 study](INJECTED_MIXER.md#v117-paired-requests) saw one fixed reply below 300 tok/s in each arm. Keep those observations in the record. The new prefill gain does not establish a generation gain.

### Historical v105 control

[Parallel preparation](PARALLEL_TAPS.md#paired-requests) improved fresh input evaluation, first-token time and total wall time in all four pairs. Retain v105 as a historical control for independent comparisons. No generation gain was established.

| Metric | v89 settings in v105 | v105 parallel preparation | Gap to goal |
| --- | ---: | ---: | ---: |
| 150K prefill | 121.591 s | 120.501 s | 20.501 s |
| Review prefill | 160.211 s | 158.465 s | 23.465 s |
| Review streaming | 193.142 tok/s | 193.478 tok/s | 8.279 s of streaming |
| Follow-ups | 149.475 tok/s | 149.669 tok/s | 5.009 s including waits |
| Fixed pooled | 317.164 tok/s | 317.253 tok/s | Passed |
| Fixed minimum | 300.660 tok/s | 302.123 tok/s | Passed |

### Parallel selection experiment

The [v103 selector comparison](QUERY_JOIN.md#paired-requests) showed repeatable fixed prefill savings. One review order regressed. Fixed streaming met both speed gates on the candidate. One same-binary control reply fell below 300 tok/s.

| Metric | v89 settings in v103 | Parallel selection | Remaining candidate gap |
| --- | ---: | ---: | ---: |
| 150K prefill | 121.342 s | 121.115 s | 21.115 s |
| Review prefill | 159.954 s | 159.361 s | 24.361 s |
| Review streaming | 193.510 tok/s | 193.577 tok/s | 8.267 s of streaming |
| Follow-ups | 149.775 tok/s | 149.834 tok/s | 4.987 s including waits |
| Fixed pooled | 317.166 tok/s | 317.587 tok/s | Passed |
| Fixed minimum | 297.269 tok/s | 300.577 tok/s | Passed |

### Four-key scoring experiment

The [v99 comparison](INDEX_REUSE.md#v99-paired-requests) also showed a reversal on review. Compare each candidate with its own controls.

| Metric | v89 settings in v99 | Four-key candidate | Remaining candidate gap |
| --- | ---: | ---: | ---: |
| 150K prefill | 120.900 s | 120.304 s | 20.304 s |
| Review prefill | 161.181 s | 159.330 s | 24.330 s |
| Review streaming | 193.512 tok/s | 193.282 tok/s | 8.302 s of streaming |
| Follow-ups | 149.641 tok/s | 149.605 tok/s | 5.017 s including waits |
| Fixed pooled | 318.627 tok/s | 318.725 tok/s | Passed |
| Fixed minimum | 302.400 tok/s | 300.461 tok/s | Passed |

### Original v89 development gaps

| Metric | v89 experimental | Still needed |
| --- | ---: | ---: |
| 150K fresh prefill | 121.734 s | Save 21.734 s (17.85%) |
| Review fresh prefill | 160.163 s | Save 25.163 s (15.71%) |
| Review streaming | 193.029 tok/s | Save 8.333 of 23.370 s |
| Follow-ups including waits | 149.272 tok/s | Save 5.062 of 19.957 s |
| Fixed pooled | 315.463 tok/s | Gain 0.537 tok/s |
| Fixed minimum | 296.902 tok/s | Raise the one miss by 3.098 tok/s |

Run `python tools/goal_budget.py` without a GPU to recompute the tables from [fixed v57](../benchmarks/coding150k.csv), [agent v57](../benchmarks/sessions.csv), [paired v89](../benchmarks/v89-trials.csv), [paired v99](../benchmarks/v99-trials.csv), [paired v103](../benchmarks/v103-trials.csv) and [paired v105](../benchmarks/v105-trials.csv). The calculation checks the binary fingerprints, input counts, cached lengths, reply ID hashes, stops and boundary headroom. It excludes the older unpacked controls. A timing budget alone cannot qualify a build. Review streaming and follow-up durations overlap.

- Fresh input starts with empty model state. Average the measured prefill seconds per independent start for each workload. Process all input tokens. Time process launch, model load, tokenization, transfer, prefill, transition to decode, first token and final output. Require lower fresh TTFT and lower full session time than matched controls. Include preparatory work in the wall clock.
- Visible generation counts the intervals between the first and last visible tokens of each reply. Pool by dividing the sum of interval counts by total streaming seconds. For the 74-file review, 4,511 intervals must fit in **15.037 s** at 300 tok/s, down from 24.157 s. Use unrounded values for decisions. This closes 87.4% of the gap to v57's fixed-prompt rate.
- Follow-up speed counts all 2,979 visible tokens on turns two through four. Divide by summed request-start to last-token time, including processing tool results and waiting for the first token. The budget is **14.895 s**, down from 20.722 s. Follow-up time overlaps generation time.
- Keep the 150K exercise and the realistic conversations separate. Show the minimum, median, spread and individual rates, fresh and warm TTFT, p50/p95 token gaps, slowest 64-interval window and full-process rate. Exclude hidden work and rejected drafts from visible output counts.

## v97 through v99 replay checkpoint

[Real Q8 and sparse index replays](INDEX_REUSE.md) ruled out doubling the projection span. Four keys per lane group cut scoring plus selection by 8.98% at the median. Every score and selection matched. The [integrated opt-in build](../benchmarks/v99-instructions.csv) retained all 497 v89 kernels and added the measured scorer. This qualified it for paired testing. The original 74-file capture matched all v89 routing and sampling records. [Full-session results](INDEX_REUSE.md#v99-paired-requests) are now available. There is no new near-capacity qualification.

## v93 through v96 checkpoint

[The sparse attention study](QUERY_LOCALITY.md) captured 23,040 full selections over nine prompt windows and ten layers. All review IDs, rendered answers, route bytes and draws matched. The initial signed-index control changed code generation. Repeat trials with the exact v89 control covered query groups of 2 through 64. No group saved time consistently across the opening. [All 497 normal verifier kernels](../benchmarks/v95-rebuild.csv) reproduced their v89 fingerprints. Keep v89 as the experimental control and v57 qualified. No new request rate was measured.

## v92 checkpoint

The [balanced 32-route gate experiment](BALANCED_GATE.md) is complete. All 176 cases matched bitwise. Doubling the block size, staging inputs or prefetching into L1 failed to improve both formats against the existing gate. No change advanced to full requests. The [Nsight Systems breakdown](../benchmarks/v92-exposure.csv) attributes 15.15 s to the specific grids tested. At long context, index scoring and selection together approach the cost of reading the selected KV rows. Measure those operations separately. Keep v89 as the control.

## v90 and v91 checkpoint

The [real Q8 replays](PROJECTION_ISSUE.md) verified 17,301,504 FP32 words and identified modest fixed-latency dependency stalls. The [shared expert inputs](SHARED_GATE.md) reduced global load sectors but did not save time consistently. Retain v89 as the prefill control. These are diagnostic results with no new end-to-end rate.

The [agent breakdown](AGENT_ROUNDS.md) accounts for the original 4.167 versus 1.876 visible intervals per round. The two narrowest widths account for 15.27 s of v89's 23.37 s of review streaming. Known tool input adds another 4.95 s before first tokens on follow-ups. Even zero first-token delay would leave the two follow-up runs at 199.86 and 199.11 tok/s. Test both the known-input graph and narrow verification before claiming a session gain.

## v86 through v89 checkpoint

The [Q6 experiment](FORMAT_DOWN.md) improved the isolated strip but reversed with order in full requests. The [packed mixer](PACKED_NORM.md) removed 120,160 launches across the opening sweeps and reduced mean prefill from 122.820 to 121.734 s fixed and 161.553 to 160.163 s on the review. Both orders also saved TTFT and process time. Review savings varied from 0.243 to 2.536 s of prefill. [All 40 replies](../benchmarks/v89-trials.csv) matched. Fixed pooled 315.463 tok/s with one reply at 296.902. The review finished in 202.403 s at 193.029 tok/s, with follow-ups including waits at 149.272 tok/s. Minimum v89 boundary headroom was 691.92 MiB fixed and 821.92 MiB agent. These are development results. All switches remain opt-in.

## v85 checkpoint

The [32-route gate](QUAD_ROUTES.md) saved 2.263 s of mean fixed prefill and 3.313 s on the code review. Mean prefill reached 122.722 and 161.397 s. The review finished in 203.738 s including startup and all turns. [All 40 replies](../benchmarks/v85-trials.csv) matched. Fixed pooled generation reached 316.505 tok/s, minimum 299.528. The review reached 192.551 tok/s and follow-ups 148.993 tok/s. Free VRAM at unprofiled reply boundaries reached 704.15 MiB fixed and 830.15 MiB agent. The study includes the original allocation failures and additional pressure during profiling. All experimental options remain off by default.

## v82 checkpoint

[Compact expert down scheduling](COMPACT_DOWN.md) saved 2.174 s of fixed prefill and 3.249 s of review prefill on average. The means reached 124.831 s and 164.105 s, respectively. All four comparisons reduced cold TTFT and full process time. [All 40 replies](../benchmarks/v82-trials.csv) matched. Fixed generation pooled 316.247 tok/s with the slowest at 300.044. The review reached 192.647 tok/s and follow-ups 149.134 tok/s. Free VRAM at reply boundaries reached 659.969 MiB, only 19.969 MiB above the floor. Keep the new option experimental. The generation margin is narrow and the combined qualification remains open.

## v78 checkpoint

[Two folded projections](FOLDED_Q8.md) averaged 125.9645 s at 150K and 165.2408 s on the review. The comparison executable with folding off averaged 126.6535 s and 166.3913 s. Pooled fixed generation fell from 317.323 to 316.325 tok/s, still above the gate, with the slowest candidate at 300.491. Review generation and follow-ups changed by less than 0.13 tok/s. All [40 replies](../benchmarks/v78-trials.csv) reproduced the recorded outputs. The lowest free VRAM was 671.125 MiB. The cold and agent gates remain open. Preserve v57.

## v76 checkpoint

[Three review sweeps](SWEEP_LIFETIMES.md#independent-starts-and-full-sessions) saved 7.30 GB of explicit weight transfers. At 150K and 192,574 tokens, mean prefill reached 127.303 and 166.179 s. The same-binary control averaged 127.768 and 167.861 s. Both review sessions finished sooner, with higher clocks, while one fixed process took 0.266 s longer. Review generation reached 192.856 tok/s and follow-ups 149.188 tok/s. All 12 fixed replies cleared 300 tok/s, but pooling them gave 315.175 tok/s, down from the control's 316.489. Both retained the 640 MiB floor and matched the [recorded outputs](../benchmarks/v76-trials.csv).

The [copy timeline](../benchmarks/v76-overlap.csv) shows more exposed transfer time in the first sweep despite the reduction in total bytes. A separate [MTP cost study](MTP_BUDGET.md) found that two-row verification by itself costs more than the review's two-token budget even without draft work. These are reasons to prioritize the main projection arithmetic and useful tokens per verification. Neither v76 arm passes all gates. No changes to qualified defaults.

## v74 and v75 checkpoint

[Six chunks per routed group](SIX_CHUNKS.md#full-requests) reached 128.864 s and 167.535 s in two fresh starts per workload. The same-binary four-chunk controls averaged 129.568 s and 170.199 s. Both used fused activation and released the prefill graphs. Cold TTFT and wall time improved on both workloads. The six-chunk review streamed at 192.837 tok/s with 149.051 tok/s on follow-ups including waits. Fixed generation pooled 313.628 tok/s with one of twelve below 300. All [40 replies](../benchmarks/v74-trials.csv) matched their references. The minimum observed free VRAM was 680 MiB. Retain v57.

[Counting all routed stages](SIX_CHUNKS.md#where-the-time-went) identified a 1.185 s reduction in exclusive expert work. SM clocks were also about 1% higher in the unprofiled six-chunk review pairs. The three large Q8 shapes still consumed 49.42 summed GPU seconds. [Nine launch variants](SIX_CHUNKS.md#v75-q8-launch-geometry) failed to produce a material gain in isolated tests.

## v73 checkpoint

[Delayed expert tails](PREFILL_GRAPHS.md#four-and-six-chunks-on-equal-input) fit 1,536 positions in the existing scratch allocation in a standalone test. The six-chunk grids reduced median time for the measured stages by 3.42% on Q4_K and 3.56% on Q5_K against fused four-chunk controls. All ranked outputs matched across 160 schedules. The worst timing regression was 25.56%. The [raw records](../benchmarks/v73-strip.csv) contain no fresh-request or agent speed claim. The [full-request comparison](SIX_CHUNKS.md) followed in v74.

## v71 and v72 checkpoint

[Writing the activated panel directly](FUSED_PANEL.md) reduced exclusive gate work by 0.925 seconds across the four profiled review sweeps. The unprofiled review fell from 172.714 to 169.255 seconds in two matched pairs. Full process time fell from 214.721 to 211.345 seconds. The fused runs had higher GPU clocks. At 150K prefill grew from 130.198 to 130.743 seconds with lower clocks. Nine wider Q8 kernels lost their end-to-end projection comparisons after packing and tails.

Review generation reached 192.203 tok/s with 148.777 on follow-ups. Fixed generation reached 314.213 tok/s, with two replies below 300. The [second-choice simulation](FUSED_PANEL.md#would-a-second-draft-choice-help) saved rounds but added an estimated 591 ms. [Stock Tensor Core profiling](TENSOR_RATE.md) found 1.544 seconds of BF16 work inside live draft ranges. Verification alone took 20.575 seconds against 15.037 seconds available for the whole generation target.

One fixed control [stopped at the VRAM guard](../benchmarks/v71-exclusions.csv). Its complete rerun and all other completed starts cleared the guard. The [graph lifetime test](PREFILL_GRAPHS.md) raised minimum free memory at fixed reply boundaries by 44 MiB twice. It missed the generation gates at 315.895 pooled and 299.933 worst. No change to the minimum is under consideration. Keep v57 and v4-slim as the qualified reference and fallback.

## v70 checkpoint

[Paired Q8 reads](PAIRED_LOADS.md) won on isolated 2,048-input projections. The six-run wheel mirror comparison saw a 1.56 s regression and a 0.24 s improvement relative to the standard four-chunk dispatch. The mean prefill cost increased by 0.66 s. The Q8 switch stays off. The new incident is independent of the frozen fixed, review and near-capacity qualification tests. It counts toward none of those gates.

## v69 checkpoint

[Four-chunk expert dispatch](FOUR_CHUNKS.md) reached **131.773 seconds at 150K** and **172.802 seconds on the 74-file review**. Both orders improved fresh TTFT and total wall time. The measured review rate was 191.777 tok/s, with 148.251 including follow-up waits. Fixed replies pooled 313.024 tok/s, with a minimum of 297.611 and three below 300. These misses block promotion. [Five offline speculation alternatives](FOUR_CHUNKS.md#why-a-higher-acceptance-count-can-cost-time) found no change large enough to warrant switching the live policy.

## v68 checkpoint

[Host overlap](HOST_OVERLAP.md) reached **132.802 seconds at 150K** and **177.815 seconds on the 74-file review**. The review finished 1.71 seconds earlier on average in two matched pairs. The 150K difference reversed between orders. Streaming reached 191.977 tok/s on review, 148.573 including follow-up waits, and 313.507 on fixed. The worst fixed reply reached 294.387 tok/s. Two of twelve missed the floor. Keep the current qualification. The [telemetry study](DEVICE_CLOCKS.md) distinguishes thermal limiting from idle and measures the impact of deliberate tool pauses outside the main comparison.

## v67 checkpoint

[Eight-head sparse attention](EIGHT_HEADS.md) reached 132.870 and 176.691 seconds of fresh prefill, with 191.663 tok/s of review streaming and 148.245 including follow-up waits. The gain failed to repeat in full review sessions. Fixed replies pooled 314.375 tok/s with a minimum of 297.872. One additional four-head control stopped during verification after five complete replies. Keep the guard and the four-head path. The next hardware study measures CPU and PCIe work during both setup and prefill.

## v66 checkpoint

[Grouped recurrence](RECURRENT_PREFILL.md) brought mean fresh prefill to **133.136 and 178.100 seconds**. It lowered TTFT and total wall time in each pair. The review streamed at 191.921 tok/s and follow-ups reached 148.289 with waits. The next candidate needs to save 33.14 and 43.10 seconds of prefill and 8.47 seconds of review streaming. Fixed replies reached 313.390 tok/s pooled with two below 300 and a low of 298.878. The free-VRAM floor remained 664 MiB. Keep the qualified baseline in place.

## v65 checkpoint

[Two-chunk prompt experts](EXPERT_WINDOWS.md) cut fresh prefill to **135.012 and 182.355 seconds**, with lower TTFT and full wall time in all four pairs. The remaining cuts are **35.01 and 47.36 seconds**. Agent generation reached 191.388 tok/s and wait-inclusive follow-ups 148.154. The candidate averaged 23.570 streaming seconds. Its 20.659 seconds of target evaluation alone exceed the 300 tok/s budget by 5.622 s. At the same yield each round needs to cost at most 6.19 ms.

The fixed result of 314.791 tok/s pooled with three replies below 300 fails both thresholds. The minimum was 299.772 tok/s. The 664 MiB minimum free at the reply checks leaves little room for an additional allocation. Keep v57 and v4-slim. Check the [backlog](OPTIMIZATION_ROADMAP.md) before changing the next candidate.

## v64 checkpoint

[Pairing expert tiles](PAIRED_ROUTES.md) improved cold openings to 141.905 and 189.158 seconds across reversed process orders. Review streaming reached 192.077 tok/s, follow-ups 148.594 and fixed streaming 312.668 with a minimum of 293.898. These still miss the combined gates. Keep the qualified fallback. See the [prioritized backlog and Strix study](OPTIMIZATION_ROADMAP.md) for estimated effects, uncertainty, prerequisites, new held-out cases and conditions for later serving work.

## v63 checkpoint

The [Q8 projection study](Q8_TILES.md) shortened fresh prefill by 0.95 s at 150K and 3.44 s at 192,574 tokens against matched controls. The remaining gaps are 45.34 s and 57.23 s. The four-turn review streamed at 192.18 tok/s, with 148.67 tok/s including follow-up waits. Fixed generation pooled 313.65 tok/s and two replies fell below 300. A control stopped at the memory guard and the repeat completed. Keep the switches experimental and v57 available.

At 2,429 rounds, the next 225 tok/s checkpoint requires saving 3.42 s. Reaching 300 requires 8.44 s. The changed width-one inputs saved only 0.046 s of exclusive time in [the trace](../benchmarks/v63-verification.csv). Compare reductions in total expert gate and down time with better draft coverage per target call. For prefill, prioritize the 50.07 s of large attention projections, 67.80 s of routed expert products and the cost of staging. Only 0.67 s of host-to-device transfers fell outside active kernels during the four measured sweeps. Preserve every input, output, headroom and quality check in the next paired run.

## v62 checkpoint

The [paired skip study](DRAFT_SKIPS.md) measured 147.43 s and 195.20 s for the two fresh prompts, 192.25 tok/s on the agent review and 148.49 tok/s on follow-ups. The same candidate delivered 311.54 tok/s on fixed replies with a 294.85 minimum. Keep v57 as the qualified reference. All combined targets remain open.

The next agent checkpoint at 225 tok/s allows 20.049 s for streaming, down from 23.464 s. Hitting 300 requires saving 8.427 s. With 2,429 verification rounds and unchanged non-verification costs, target evaluation would need to average about 5.00 ms per round, down from 8.47 ms. Use [the per-round Nsight trace](../benchmarks/v62-targets.csv) to prioritize width-one and width-two input products. The [shared-scale gate experiment](DRAFT_SKIPS.md#prefill-experiment-with-shared-quantization-coefficients) missed both prefill batch sizes. Revisit the dense Q8 projections including activation staging. The fresh prefill gaps are 47.43 s at 150K and 60.20 s on the full review.

## Frozen workloads

1. **Fixed 150K.** Replay [v57 arguments](../benchmarks/v57-args.json) through `spec150.exe`. Two independent unprofiled processes each evaluate exactly 150,000 tokens with 512 output positions reserved. Each produces one fresh reply and five prefix hits. Retain seeds 16–21, all 4,262 visible IDs, output bytes and twelve EOS stops.
2. **Agent review.** Replay the local `agent57-cache-packed` history with the original 74 files, messages, tool feedback, seeds 16–19, 1,536-token cap per turn and 8,192-position continuation reserve. Capacity is 200,960. Start at 192,574 and finish at 199,194 occupied tokens. Retain all four turns, including the capped first answer, the other three EOS stops and all 4,515 visible IDs. Use two independent fresh processes per build. The published v57 session was measured once, so rerun its control.
3. **Independent transfer tests.** Keep the following [frozen agent tasks](../benchmarks/README.md#new-multi-turn-investigation) out of tuning. Establish new v57 controls on their original histories. Earlier v30 rates only describe the earlier build. Compare final candidates against v57 in both execution orders. Require a repeatable visible speed improvement with lower whole-session time on at least two tasks. Report all three, including regressions, timeouts and task failures.

| Frozen case | Work | Opening tokens | Turns |
| --- | --- | ---: | ---: |
| `ledger` | Repair duplicate invoice totals and process test feedback | 251,669 | 6 |
| `rollout` | Evaluate release readiness against CI results | 248,830 | 6 |
| `hot` | Investigate rare expert traffic | 251,633 | 4 |

Use the local `--history` labels `agent57-cache-packed`, `agent30-ledger-live`, `agent30-rollout-live` and `agent30-hot-live` with the corresponding cases in [the agent harness](../tools/agent15.py). Reuse the source histories and replay the tools. Generate every answer afresh. Verify the resulting input bytes against the control before comparing timings.

Keep prompts, order, target sampling, parser behavior, tool replies, output caps and stopping policies fixed. Use the original native text stream with one active request. Freeze the full 248,320-logit target, temperature 1, top-k 20, top-p 0.95 and RNG order. Start with v57's 26,624-row DFlash2 draft table and up to seven proposals. Changes to draft work or batching must preserve target outputs. Never use future replies, route traces or benchmark identities as runtime hints. Check the model and draft hashes, transcript hashes, effective options, executable, driver and loaded libraries before timing.

## Engineering sequence

1. **Verify comparability.** [The v57 starting point](PACKED_ACTIVATIONS.md) and [the first fresh controls](../benchmarks/v58-trials.csv) are recorded. For new qualification runs verify v57 with `python tools/check57.py` and fresh controls. Use NVIDIA Nsight Systems on actual early, middle and tail prefill chunks, the prefill-to-decode transition and representative whole agent turns. Separate CPU gaps, GPU work, copy overlap and waits. Check the binary and CUDA event counts. Use Nsight Compute on the largest costs by total time, checking bandwidth, occupancy, instructions, register pressure and memory sectors. Keep all profiler timings separate from qualification.
2. **Reduce prefill time.** Compare batched Q8 and routed expert matrix products, grouping by expert, chunk sizes, scratch reuse and scheduling across layer sweeps. Measure exact prefill work per segment. Test CPU row gathering, pinned double buffers, asynchronous PCIe transfers and GPU reuse against measured host and device bandwidth. Include the cost of preparing weights. Verify accumulation order and sampled outputs before scaling up.
3. **Make agent rounds cheaper.** [Widths one and two](../benchmarks/v57-session-widths.csv) account for 1,843 of 2,404 rounds and 66.58% of agent verification time. At the same round count, 300 tok/s allows 6.255 ms per round. Test narrow projections, router and gate kernels, graph submission, sampling and rollback overlap. Trace the 22.36 GB of expert requests and 3.64 GB of KV requests. Test protected hot experts, retention and prefetch against misses and wasted transfers. Execute every routed and shared expert.
4. **Increase useful tokens per round.** The review averages 1.88 visible intervals per round versus 4.17 on the fixed prompt. Measure draft acceptance by position, proposal cost, rejected work and correction latency. Test confidence-based scheduling and draft coverage. Check the selector, target shortlist, every rollback length and an immediate divergent continuation. Reprofile after each material change. Use Strix, Magnitude and other runtimes for ideas and verify results locally.
5. **Combine and qualify.** Compare control and candidate in opposite orders on the same machine, without overlapping jobs. Freeze the candidate before final trials. Keep all attempts, labels and independent process IDs. Investigate discrepancies rather than selecting the fastest runs. Treat 225, 250 and 275 agent tok/s as checkpoints. Continue toward 316.32 after reaching 300 while measured opportunities remain. Report any residual gap and the evidence for the remaining costs.

## Correctness, safety and publication

- Require identical prompt and output IDs, rendered bytes, stops and task results against matched controls. Exercise prefix restore, tool continuation, sparse selection and rollback. Carry forward the [known quality limitations](PACKED_ACTIVATIONS.md#correctness-and-scope). A matching output can still contain a coding error.
- Preserve context, checkpoint precision and KV fidelity. Before each run check for competing processes and at least 23,000 MiB free VRAM. Require at least 640 MiB free at reply boundaries. Check peak CUDA allocation, WDDM dedicated and shared use, host RAM, sustained clocks, temperature, power, PCIe negotiation, sampled RX/TX and requested bytes separately. Reject OOMs, silent truncation, paging regressions and incorrect output.
- Keep v57 and v4-slim available for rollback. Do not start a server. Stop benchmark and profiler processes after testing. Publish methods, negative results, anonymized measurements and replay commands. Keep raw private histories, model files, binaries and profiler archives local. Update the project guides and commit each turn through the configured GitHub bot.
