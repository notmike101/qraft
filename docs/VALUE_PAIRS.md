# Paired values in sparse attention

[CUDA implementation](../src/value_pairs.cuh) · [Probe](../tests/query_tiles.cu) · [Boundary tests](../tests/edge_attention.cu) · [Earlier tile study](QUERY_LOCALITY.md)

## v130 sparse replay

The [earlier locality study](QUERY_LOCALITY.md) saved DRAM traffic but incurred extra work. This experiment asks whether two independent attention splits can share a block and reduce the number of warp instructions. The v121 profile had 7,510 full-batch attention calls in the review, enough to test a change worth a few hundred microseconds per call.

Each 256-thread block uses two teams of 128 threads. Each team handles one 64-key split and four query heads. A warp scores eight keys twice with the original reduction tree. A warp then owns both halves of a head for softmax, preserving the XOR reductions and their sum. Each thread loads two adjacent FP16 value components together and accumulates them independently in FP32 in key order. They share the probabilities. Each pair of outputs uses an aligned float2 store. The model, selection and number of products stay the same.

Use [captured selections](../benchmarks/v93-locality.csv) at nine offsets across all ten sparse layers. Inputs and cache values are deterministic test data. Each of the 90 cases runs on two seeds with balanced order. Check all 34,609,152 used partial floats and 1,048,576 combined floats per full batch bitwise, together with unused storage and guard regions. Time the split plus combine with CUDA events. Collect Nsight Compute counters separately on nine selections. [Raw timings](../benchmarks/v130-tiles.csv) · [Matched comparisons](../benchmarks/v130-summary.csv) · [Counters](../benchmarks/v130-compute.csv) · [Instructions](../benchmarks/v130-instructions.csv)

| Arm | Median time change | Faster cases | Mean warp instructions, millions | Mean DRAM MB | Registers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current four heads | — | — | 330.415 | 617.221 | 127 |
| Separate score groups, unroll 16 | −22.357% | 180/180 | 275.279 | 638.035 | 128 |
| Joint scores, unroll 16 | −22.291% | 180/180 | 275.279 | 638.242 | 128 |
| Separate score groups, unroll 4 | −21.225% | 180/180 | 279.473 | 638.988 | 128 |

The first variant won by 20.28–24.25% across the 180 cases. Median changes were −22.17% with the control first and −22.42% with the candidate first. DRAM bytes increased while instructions fell. Weighting the [three sweep estimates](../benchmarks/v130-estimate.csv) by launch count projected 2.87 and 3.02 s saved across the two seeds. This excludes dense handling, changes in clocks and all other work. Advance the first variant to full requests.

## v131 production path

The experimental verifier flag `--pair-values` requires fresh prefill, fast attention with 33 splits and four query heads. A 17 × 4 × batch grid replaces 33 × 4 × batch. Split 32 still handles the short tail with the original code. Through token 2,051 each block handles its two dense splits serially with a barrier. From token 2,052 it can read the complete 512-entry index. Checking the device position within each block handles mixed batches under CUDA graph replay. Generation and verification retain their prior kernels. No additional persistent buffer or user setting is required.

All [517 pre-existing kernels](../benchmarks/v131-instructions.csv) retained their SM 86 instruction bytes. The boundary executable and verifier use the same [three measured kernels](../benchmarks/v131-probe.csv). Two independent seeds passed [98 bitwise comparisons](../benchmarks/v131-edges.csv), covering lengths 1–2,304, mixed dense and sparse batches and tails ending at 150,000, 192,574, 251,669 and 262,144. Check the partials, four combine modes, sentinels and fences. Compute Sanitizer memcheck reported zero errors across the transition and the final four positions.

## Full review under Nsight Systems

Replay the v117 review with the one additional flag, node-level graph tracing and audit streams. All 61,623,680 logical routing decisions for the 192,574-token opening and the full target draw log matched byte for byte. The [checksums](../benchmarks/v131-checks.csv), [turn audit](../benchmarks/v131-audit.csv), [2,429 rounds](../benchmarks/v131-targets.csv) and [verification kernels](../benchmarks/v131-verification.csv) preserve the same outputs, widths, graph node counts and rollback counts. Verification retained the original attention split on all ten layers per round.

| Review measurement | v117 trace | v131 trace |
| --- | ---: | ---: |
| Median split early / middle / late, µs | 1,565 / 1,666 / 1,702 | 1,200 / 1,226 / 1,267 |
| Summed split, s | 12.584 | 9.320 |
| Split alone or with transfers, s | 12.584 | 9.319 |
| Split alone, s | 12.464 | 9.230 |
| Summed combine, s | 1.373 | 1.376 |
| Exclusive Q8, s | 71.229 | 71.845 |
| Exclusive gate and down, s | 39.741 | 40.018 |
| H2D outside kernels, s | 1.007 | 1.006 |
| Three full sweeps, s | 152.697 | 150.499 |

[Reference medians](../benchmarks/v131-attention.csv) · [New medians](../benchmarks/v131-periods.csv) · [Kernel totals](../benchmarks/v131-shapes.csv) · [Disjoint intervals](../benchmarks/v131-timeline.csv) · [Transfers](../benchmarks/v131-sweeps.csv)

One exclusive interval contains only one kernel family and may overlap a copy. The split saved 3.264 s there. The sweeps improved by 0.560, 1.093 and 0.545 s, or 2.198 s in total. Each trace used the same launch counts, 22.338 GB H2D and 185.266 GB D2D. Other kernels took more time in the new trace. These separate profiling sessions identify where time changed. They cannot isolate thermal drift or measure unprofiled request latency. The sweeps exclude the last 318 opening positions and final setup.

## Matched requests

Run the same v131 executable in eight independent processes. Both settings use the v117 options. Only the candidate adds `--pair-values`. Both leave row aging and the three-tile gate off. Alternate which side runs first for each workload. Each review includes all 74 files and three follow-ups. Each fixed process includes five prefix hits after the initial reply. [Every turn](../benchmarks/v131-trials.csv) · [Start order](../benchmarks/v131-attempts.csv) · [Sweep progress](../benchmarks/v131-chunks.csv) · [Clock and energy windows](../benchmarks/v131-power.csv)

| Mean or pooled metric | 150K control | 150K paired | Review control | Review paired |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 9.109 | 9.042 | 7.593 | 7.615 |
| Tokenization, ms | 26.77 | 24.94 | 95.43 | 102.23 |
| Fresh prefill, s | 119.166 | **117.544** | 158.085 | **154.249** |
| Cold TTFT, s | 120.475 | 118.856 | 159.507 | 155.677 |
| Warm TTFT, ms | 10.54 | 10.53 | 1,663.92 | 1,663.71 |
| Whole process, s | 140.494 | 138.594 | 200.243 | 196.306 |
| Pooled visible tok/s | 317.441 | 317.365 | 193.335 | 193.365 |
| Slowest reply, tok/s | 301.445 | 302.068 | 182.378 | 182.404 |
| Follow-ups including waits, tok/s | — | — | 149.637 | 149.646 |
| Minimum free at reply boundaries, MiB | 753.33 | 753.33 | 877.33 | 877.33 |

Cold TTFT uses the request timer. Process time includes startup, all turns and shutdown. These intervals overlap. Streaming divides all first-to-last intervals by their combined duration. Follow-ups include waiting for the first token.

| Workload and order | Prefill control → paired, s | Saved prefill / TTFT / process, s | Mean SM MHz control → paired |
| --- | ---: | ---: | ---: |
| Review, paired first | 158.387 → 152.851 | 5.537 / 5.519 / 5.255 | 1,338 → 1,363 |
| Fixed, control first | 119.325 → 117.552 | 1.772 / 1.772 / 2.129 | 1,348 → 1,333 |
| Fixed, paired first | 119.008 → 117.536 | 1.472 / 1.466 / 1.671 | 1,351 → 1,334 |
| Review, control first | 157.783 → 155.647 | 2.137 / 2.141 / 2.618 | 1,341 → 1,329 |

The review gain varied with clocks. Only the largest gain coincided with higher candidate clocks. The two fixed pairs both improved despite lower clocks. The last fixed sweep lost 28 ms in reverse order. Mean GPU utilization was 99.73–99.82% during the observed windows. Sampled board energy fell in all four pairs. Two starts per setting cannot establish a stable effect size across days.

All 40 replies matched input, token IDs, rendered bytes, stopping decisions and task checks. [Round counts](../benchmarks/v131-rounds.csv), acceptances, rollback counts and expert and KV demand matched. Review stayed at 2,429 rounds with 2,085 accepted of 3,012 proposed, or 1.86 visible intervals per round. The verifier spent only 0.421 exclusive seconds in attention splits across all widths. Extending the same kernel to short batches could at best recover a small part of the missing 8.29 streaming seconds.

**Decision.** Keep paired values as the next experimental prefill control. The mean savings were 1.622 and 3.837 seconds in fresh prefill and 1.900 and 3.937 seconds over complete processes. The fixed gate passed for both arms, with a 0.076 tok/s pooled decrease for the candidate. Neither generation difference supports a speedup claim. Keep v57 qualified. Combining this with [v128 retention](EXPERT_INTERSECTIONS.md#matched-reviews), comparing against earlier controls and testing held-out tasks all require independent measurements.
