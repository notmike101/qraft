# Wider Q4 expert tiles and draw-aware verification

[Performance goal](PERFORMANCE_GOAL.md) · [First prefill trace](PREFILL_SWEEPS.md) · [Replay commands](../benchmarks/README.md#v59-expert-and-scheduling-study)

This experiment uses Qraft's standalone CUDA verifier on the RTX 3090. The two changes live behind separate switches. Both measurements use the same [build](https://github.com/notmike101/qraft/commit/ef55216), with the previous `--shape-q8` optimization enabled. The agent pair ran candidate first. The fixed pair ran control first. The [v57 configuration](../benchmarks/v57-args.json) remains the qualified reference.

## Results from fresh starts

[Each trial](../benchmarks/v59-trials.csv) starts from an empty model state. The agent case opens 74 files with 192,574 tokens. It processes three more turns of tool feedback and finishes at 199,194 occupied tokens. The fixed case opens 150,000 tokens once and restores that prefix five times within its process.

| Workload | Mode | Prefill s | Fresh TTFT s | Process s | Pooled tok/s | Lowest tok/s | Follow-ups with waits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent | Control | 207.52 | 208.95 | 250.36 | 186.70 | 178.03 | 143.57 |
| Agent | Candidate | 203.30 | 204.72 | 245.77 | 188.56 | 179.11 | 145.02 |
| Fixed | Control | 156.25 | 157.57 | 176.90 | 313.73 | 300.67 | — |
| Fixed | Candidate | 154.20 | 155.51 | 175.17 | 314.65 | 300.58 | — |

The agent opening saved 4.22 s (2.03%) and the complete session saved 4.59 s. The pooled rate rose 0.99%. Four-turn throughput including all setup and waiting was 18.37 tok/s. One run per setting cannot establish the repeatability of differences this small. The [sampled clocks](../benchmarks/v59-hardware.csv) differed slightly. Median SM frequency during the candidate prefill was 1,380 MHz against 1,365 MHz for the control. Median utilization was 100% in both. The active link was PCIe Gen 3 ×8.

The candidate saved 2.05 s in the fixed prefill. Both settings preserved all 2,131 output IDs, bytes and six EOS stops. The candidate needed 507 rounds against the control's 510. The narrowest margin above 300 tok/s shrank from 3.57 ms to 3.12 ms (seed 17) and the slowest 64-interval window improved from 210.88 to 222.41 tok/s. The candidate missed the pooled 316 tok/s threshold. There was one fixed candidate start and six replies, so these measurements also fall short of the twelve-reply requirement.

The processes include model setup and prompt construction. The agent candidate logged 7.259 s in native startup, including 195.19 ms for GGUF mapping and tokenizer initialization and 102.79 ms for preparing and tokenizing the prompt. The corresponding control values were 7.523 s, 190.49 ms and 95.30 ms. Request TTFT starts after startup. [Cumulative prefill times](../benchmarks/v59-chunks.csv) include every prompt position. The final prefill timer also includes draft restoration and synchronization. The fixed candidate logged 9.073 s startup, 200.24 ms mapping and 24.85 ms prompt preparation. Its control logged 8.789 s, 191.11 ms and 23.03 ms respectively. Minimum device headroom at reply boundaries was 690 MiB on the fixed runs and 812 MiB on the review. WDDM dedicated memory peaks held at 22.37 and 22.25 GiB respectively with 23.04 GiB shared. All post-turn draft audits and profiling runs are separate from the timed trials.

### How each agent turn changed

| Turn | Visible tokens | Control tok/s | Candidate tok/s | Control rounds | Candidate rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cache trace | 1,536 | 178.03 | 179.11 | 851 | 839 |
| Traffic analysis | 612 | 188.77 | 189.87 | 328 | 327 |
| Speed bound | 1,185 | 198.60 | 202.63 | 588 | 569 |
| Handoff | 1,182 | 186.26 | 187.70 | 637 | 623 |

All four task cues passed in both processes. The first answer hit the 1,536-token cap. The following answers stopped on EOS. The hashes, all token IDs and rendered output bytes matched v57. The task checks still have the [quality limitations of that reference](PACKED_ACTIVATIONS.md#correctness-and-scope). The worst 64-interval window rose from 116.62 to 118.52 tok/s. The first answer's p95 gap increased from 14.33 to 14.84 ms. A higher pooled rate does not guarantee smoother delivery.

### The prefill change

`--wide-q4` uses the [eight-row tile](PREFILL_SWEEPS.md#wider-routed-expert-tiles) for packed 2048 → 512 Q4_K gate and up projections, with 240 or 256 input positions. The 5–8 route tiles use the wider kernel. Groups of 1–4 keep the short kernel. The other quantizations and down projections are unchanged. Every position still uses all eight routed experts and the shared expert. The engine requested the same 60 sweep transfers totaling 29.19 GB on both agent runs.

### The scheduling change

Qraft's fixed-prompt speed depends on verifying several likely proposals per target pass. In a coding conversation many proposals are less certain. The new scheduler uses one more piece of information already available locally. The target samples from sorted probabilities with the next draw from its random engine. A draw near the low end is more likely to select the highest-ranked token.

1. Keep the standard v57 decision until at least 16 completed rounds in this reply. Continue to use it whenever the reply has averaged at least 2.5 committed positions per round.
2. Otherwise copy the current random engine and preview seven canonical draws. The live engine remains untouched. The [host test](../tests/draw_policy.cpp) checks this assumption on the measured MSVC standard library, including one-item probability lists.
3. For each draft confidence `p` and corresponding preview `u`, estimate agreement as `sqrt(p) × ((1 − a) × p + a × I[u < p])`. Here `I` is 1 when the condition holds and 0 otherwise. The tested weight `a` is 0.5. The estimate retains the original calibration in expectation for a uniform draw. Draft confidence over the shortlist is only a proxy for the target's first-rank mass.
4. Apply the [original cost rule](VERIFY_COSTS.md) and its v57 prices to these estimates. The proposed IDs still come from the draft's highest rescored choices. The target still evaluates 248,320 logits, samples at temperature 1, top-k 20 and top-p 0.95, and commits the verified prefix. A poor prediction can waste work. It cannot authorize a token.

The [offline screen](../benchmarks/v59-forecast.csv) compares ten weight and marginal-rate pairs with and without the history condition. The fixed data came from the historical v56 proposal audit and the agent data from a new v58 audit. For every possible anchor the host program reads draft confidence, computes the decision and writes it before the Python replay uses observed agreement to advance. Input messages, target outputs and recorded routes are absent from the live rule. Estimates use mean v57 cost by turn and width. This exploratory selection is not independent validation.

At the existing price of 250 tok/s, an unconditional weight of 0.5 predicted a 1.51% fixed slowdown. The history condition instead predicted a 0.53% reduction in fixed round time and 0.89% in agent round time. A weight of 1 predicted a 1.05% agent slowdown even with the history condition.

## Remaining cost

[Measured width counts](../benchmarks/v59-rounds.csv) show 2,358 rounds instead of 2,404. Accepted proposals rose from 2,110 to 2,156, out of 3,083 and 3,173 respectively. Acceptance as a fraction of proposals fell even as the engine committed more tokens per round. Rollbacks fell from 697 to 672. Expert requests fell by 20.72 MB, while KV requests rose by 34.19 MB. The effect on total requested bytes was a small increase.

The agent streamed 4,511 visible intervals in about 23.92 s. The 300 tok/s target allows 15.04 s. At the observed round count the total budget is 6.38 ms per round, including the draft and rollback. The unprofiled verifier alone used 20.46 s. Even eliminating all work outside verification would leave the target out of reach at the current width distribution.
