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

## Where the four turns spend time

A separate Nsight Systems capture used the same executable and transcript with `--audit-draws` enabled. A Python parent supplied the three stdin handshakes. The native verifier loaded the original tool responses. The narrow projection test compiled on the CPU during part of the diagnostic capture. The unprofiled trials ran separately. The [extractor](../tools/session59.py) checks the binary hash, arguments, output, stops, cache and width counters against the timed candidate. The capture includes diagnostic replay after each turn. Its durations describe where the GPU worked. Use the unprofiled trials above for user-visible rates.

### Opening the repository

The four [prefill sweeps](../benchmarks/v59-sweeps.csv) covered 192,256 positions in 751 chunks. The [timed opening](../benchmarks/v59-chunks.csv) also includes the last 318 positions and the transition into generation. Inside the sweeps, 200.824 of 202.718 profiled seconds had at least one kernel running. Explicit host-to-device copies moved 29.636 GB in 4.595 s, including n-gram data beyond the engine's 29.192 GB of sweep requests. Of the transfer time, 3.932 s overlapped kernels and 0.664 s fell outside them. Other copies alone occupied 0.445 s and the remaining 0.785 s had neither kernels nor copies. CPU n-gram gathering took 0.363 s across the four ranges, including overlap.

| [Kernel family](../benchmarks/v59-shapes.csv) | Summed GPU seconds |
| --- | ---: |
| Dense Q8 products, `staticPrompt` | 83.985 |
| Grouped experts, `matrixExpert` | 53.216 |
| Wide expert tiles, `routedTile` | 17.768 |
| Attention, `attendTile` | 12.490 |
| Recurrent updates, `delta` | 11.201 |
| Index projections, `indexPanel` | 5.171 |

The first three families account for 154.97 s. Hiding the remaining host-to-device copies alone would recover under a second of these sweeps at the observed schedule. The copy counters omit reads of mapped host memory by kernels. The overlap calculation cannot measure how much simultaneous traffic slows kernels. The matrix products warrant the next prefill experiment.

### Waiting for tool results to enter the model

The three [unprofiled waits](../benchmarks/v59-waits.csv) totaled 5.189 s. The timer through bulk input processing covered 5.117 s (98.6%), starting at request entry and including input preparation. Qraft processed 600, 744 and 744 positions in batches of eight. The remaining 18 positions across the three turns use the final path that produces logits. The total time left after bulk processing was 71.8 ms.

The [profiled bulk ranges](../benchmarks/v59-known.csv) contained 261 graph launches with no sampling kernel. The largest summed costs were `copyPlanes` (0.985 s), `tiledGate` (0.954 s), `coldGate` (0.646 s), `panelDown` (0.583 s) and `jointPanel` (0.496 s). These kernels can overlap. The CSV repeats each turn's span and busy time on every kernel row. Count each turn once for wall time. A useful follow-up test would group several known batches for expert reuse, with the final logits and every recurrent update checked against the original path.

### Verifying generated tokens

In unprofiled generation, 1,735 rounds at widths one and two used 12.831 s of verification and 15.356 s including other round work. Those rounds alone exceed the 15.037 s budget for the whole conversation's visible intervals. The [2,358 profiled rounds](../benchmarks/v59-targets.csv) show the following distribution. Input combines `gdnInput`, `jointPanel` and `qkvProjection`. The busy column counts the union of kernel intervals. The other columns can overlap.

| Width | Rounds | Mean target ms | Busy ms | Input ms | Resident gate ms | Down ms | Expert copy ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 771 | 7.413 | 6.383 | 1.302 | 0.753 | 0.597 | 0.321 |
| 2 | 964 | 9.345 | 8.054 | 1.279 | 1.220 | 0.737 | 0.459 |
| 3 | 256 | 11.024 | 9.635 | 1.288 | 1.710 | 1.022 | 0.650 |
| 4 | 149 | 12.735 | 11.279 | 1.406 | 2.057 | 1.249 | 1.043 |
| 6 | 138 | 15.386 | 13.940 | 1.522 | 2.799 | 1.709 | 1.182 |
| 8 | 80 | 19.518 | 18.030 | 1.884 | 3.567 | 2.181 | 2.314 |

The [post-turn audit](../benchmarks/v59-audit.csv) compares the offline agent forecast of 2,359 rounds with the 2,358 rounds observed. The guard allowed draw previews on 2,184 of the 2,358 live anchors. At 2,326 anchors at least one of seven draft confidences differed from the previous audit. Replaying the old confidences at the **actual** candidate anchors and history changed six width decisions. One recorded proposal match length differed. The feature hashes and sampled mass matched at all 4,515 visible positions. The evidence shows sensitivity to the draft trace. It does not isolate which operation changed a confidence.

## Narrow Q8 input experiment

The [isolated CUDA test](../tests/narrow_input.cu) uses block zero's Q8 weights for 12,288 main and 64 auxiliary rows, each with 2,048 inputs. Width one uses raw FP32 input and width two uses the packed layout. All eight variants matched every output bit and the trailing guard region against the engine kernels for the deterministic inputs. Two processes each performed twelve timed passes alternating forward and reverse order. Each [sample](../benchmarks/v59-narrow.csv) averages 64 launches rotating among four weight copies. Compare medians within each process and order before taking the median and worst percentage savings across the four comparisons.

| Width | Best arm | Control µs | Test µs | Median time saved | Worst time saved | DRAM throughput, % of peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7 | 34.498 | 33.495 | 3.05% | 2.83% | 84.14 → 88.77 |
| 2 | 5 | 34.691 | 34.507 | 0.52% | 0.23% | 85.55 → 86.40 |

Both winners assign two rows per warp, unroll four iterations and distribute scale words with warp shuffles. Arm 7 also changes how Q8 codes convert to floats. Arm 2 slowed width two by 9.51%. [Nsight Compute](../benchmarks/v59-narrow-compute.csv) measured about 27 MB of DRAM reads per launch throughout. Arm 7 reduced global load sectors from 4.15 million to 2.42 million while instructions rose from 5.18 million to 6.87 million. No measured kernel used local load sectors.

These variants remain in the test executable. Multiplying the median differences by 30 Gated DeltaNet layers and the observed 771 and 964 rounds suggests about **29 ms** across the session if every layer gave the same savings. Closing the visible generation gap requires about **8.89 s**. The isolated estimate omits interactions with the surrounding graph. It gives little reason to prioritize this change alone.
