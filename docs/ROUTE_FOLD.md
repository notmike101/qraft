# Reducing routed expert outputs

[Reproduction](../benchmarks/README.md#v109-routed-down-reduction) · [Activation layout](COMPACT_DOWN.md) · [Wider gate](QUAD_ROUTES.md) · [Reference scatter](../src/scatter.cuh)

## Where the time goes

The [v105 review profile](../benchmarks/v108-timeline.csv) attributed 42.67 s of exclusive kernel time to grouped and single expert stages. The [v92 breakdown of v89](../benchmarks/v92-exposure.csv) measured 9.70 s for the 16-route Q6_K down grid and 4.28 s for Q5_K. A 3% reduction in those two grids would save about 0.42 s before other effects. The [v108 comparison](LANE_DELTA.md#paired-requests) showed that a gain this small can disappear over a full request. Measure the entire routed operation before pursuing integration.

## v109 swapping activation loads

[Implementation](../src/grouped.cuh) · [Standalone launch](../tests/compact_down.cuh) · [Ordered tree checks](../tools/fold_routes.py)

Each warp produces four output channels for up to 16 expert assignments. Every lane accumulates its share of all 64 dot products. The warp then performs two sets of 32 reductions. The first stage exchanges a value with the lane 16 places away. The original code selects a send register and a local register based on which half of the warp is executing.

The experiment exchanges the two four-route activation groups within each eight-route tile for lanes 16–31. Every lane can now send its upper register and keep the lower one. The original activation layout, weights, multiply sequence, assignment lists, output placement and residual grids stay fixed. The first XOR step orders the operands by lane. The four subsequent steps use the ordinary reduction. The [host test](../tools/fold_routes.py) compares ordered trees of (route, output channel, K lane) for occupancies 13 through 16. These include partly filled tiles. The CUDA check compares every ranked FP32 output bitwise.

### Method

The [strip harness](../tests/group_span.cu) uses actual Qwen4 model weights from layers 2, 7, 16, 23, 24, 25, 32 and 39. It uses the frozen 192,574-token review's expert assignments at positions 0, 68,864, 130,816, 174,336 and 189,184. Input activations are deterministic synthetic FP32 values. Each strip processes two consecutive windows of 1,536 positions. All arms include zeroing, routing lists, input staging, gate/up, activation, down, residual grids and scattering. One CUDA event observation averages three complete strips after a warm-up. This interval excludes input synthesis, checkpoint loading and output checks.

Two processes use different seeds. Each has ten measured passes per real case, five in each relative order. A comparison uses medians within a seed, layer, position and order. Negative percentages mean less time. Six additional constructed distributions per layer and seed exercise skew and list limits outside the timing sample. Each of the 176 comparisons for correctness checks 50,331,648 FP32 words and both output and workspace fences, with 425,472 bytes left over in the existing workspace. The timing sample contains 1,600 observations. Two independent sanitizer probes use layers 2 and 25 at position 130,816. Separate Nsight Compute reports cover every kernel in both arms for those two cases.

### v109 evidence

[All observations](../benchmarks/v109-strip.csv) · [Order comparisons](../benchmarks/v109-summary.csv) · [Compute counters](../benchmarks/v109-compute.csv) · [GPU instruction hashes](../benchmarks/v109-instructions.csv)

All output and fence checks passed. Compute Sanitizer reported zero errors. All 25 shared six-chunk kernels matched the v105 instruction fingerprints. Two new kernels implement the changed load and first reduction stage.

| Gate / down | Faster comparisons | Median change | Control first | Candidate first | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K / Q5_K | 0/40 | +2.211% | +2.245% | +2.188% | +2.011 to +2.837% |
| Q4_K / Q6_K | 40/40 | −0.283% | −0.262% | −0.298% | −0.415 to −0.111% |
| Q5_K / Q6_K | 71/80 | −0.215% | −0.204% | −0.296% | −0.719 to +0.363% |

| Main down grid, two windows | Q5_K control | Q5_K swapped | Q6_K control | Q6_K swapped |
| --- | ---: | ---: | ---: | ---: |
| Compute duration, ms | 4.102 | 4.423 | 5.232 | 5.256 |
| Warp instructions, millions | 1,538.86 | 1,527.50 | 2,167.12 | 2,131.82 |
| Registers | 168 | 168 | 166 | 168 |
| Local load sectors | 0 | 22,953,984 | 0 | 0 |
| Local store sectors | 0 | 17,215,488 | 0 | 0 |
| Mean issue activity | 68.08% | 62.95% | 75.12% | 73.37% |

**Decision.** Reject the Q5_K load swap. It lowered instruction count but introduced local memory traffic and lost every comparison. Preserve the Q6_K result for comparison. It saved a median 0.255% on the full strip and won 111/120 comparisons across the two gate types. Its two profiled down kernels alone ran slightly longer. The profile and event measurements have different scopes and workloads. No fresh-request savings are claimed. Test moving the permutation into gate output stores to recover ordinary down loads while simplifying more of the reduction. Leave v105 unchanged.

## v110 permuting the gate stores

[Gate stores](../src/routed_tiles.cuh) · [Gate launcher](../tests/quad_routes.cuh) · [Strip results](../benchmarks/v110-strip.csv) · [Paired summaries](../benchmarks/v110-summary.csv) · [Compute counters](../benchmarks/v110-compute.csv) · [Instruction hashes](../benchmarks/v110-instructions.csv)

The earlier load swap introduced extra address calculations on the consumer. A gate output serves many down warps. Move the permutation to the 32-route and 16-route gate stores and leave the consumer's load addresses unchanged. For feature `col`, store each activation at its original route index XOR `(col % 32) / 4` using integer division. This maps each group of eight routes onto itself, including unused positions. At distances 16, 8 and 4 the partner lane now supplies the matching route from its upper registers. Distances 2 and 1 still use the original scatter. All levels keep lower-lane operands first.

The width-eight and short grids retain their original layout. Every consumer can read the existing buffer at its usual address. The host test also checks all 512 feature positions, both producer widths and every starting tile alignment modulo four. Both seeded runs use the same strip protocol as v109, with seeds 110 and 111.

**Control mismatch.** Both sanitizer probes reported zero errors. All 176 full-strip comparisons passed bitwise. The v110 load addresses and stores avoided the Q5_K local traffic. However, introducing a temporary component variable in the shared writer changed the compiled control's two 32-route gate kernels. Their static instruction counts remained at 2,192 and 2,240, yet disassembly differed at 362 and 348 instruction positions. The other 23 shared kernels matched v105. The [checker](../tools/route110.py) records only these exact hash differences and identifies the control as invalid.

The diagnostic Q5_K median changed by +0.009% (16/40 wins) and Q6_K by −0.779% (118/120 wins). **Exclude these numbers from performance claims.** Rebuild with the original store expression intact and require all 25 control kernels to match before repeating the screen.

### Measuring the available time

[Full window intervals](../benchmarks/v110-windows.csv) · [Nsight Systems extraction and replay pricing](../tools/route_cost.py)

The existing v105 trace contains 4,750 full six-chunk windows. Each starts at the first distribution kernel and ends at the last down grid. This excludes the preceding count clear and includes internal gaps and overlap. The trace showed 1.683 ms of overlapping adjacent timestamps and 1.576 ms of gaps across these windows. The extraction checks each twelve-kernel sequence, both weight types, all launch dimensions and the disjoint window endpoints. Gate and down columns sum kernel durations inside the intervals.

| Gate / down | Windows | Joined s | 32- and 16-route gates s | 16-route down s |
| --- | ---: | ---: | ---: | ---: |
| Q4_K / Q5_K | 1,750 | 13.452 | 6.493 | 4.271 |
| Q4_K / Q6_K | 1,000 | 8.655 | 3.736 | 3.240 |
| Q5_K / Q6_K | 2,000 | 17.653 | 7.696 | 6.478 |

Multiplying these joined times by the corresponding median strip change per order gives a rough scale for prioritization. The samples use synthetic inputs and only eight layers. Clock state and scheduling differ between standalone probes and the full engine. The calculation cannot establish request savings.

## v111 matched controls

[All timings](../benchmarks/v111-strip.csv) · [Order and seed breakdown](../benchmarks/v111-summary.csv) · [Nsight Compute](../benchmarks/v111-compute.csv) · [GPU instruction hashes](../benchmarks/v111-instructions.csv)

The [new store helper](../src/routed_tiles.cuh) keeps the original assignment intact for the control. Disassembly verified the 25 common kernels against v105 before the repeat. The two 16-route down kernels match v110, while all four experimental gate kernels changed. Only v111 is eligible to assess the producer approach against v105. The independent processes use seeds 111 and 112. Every profiled launch is matched to its full kernel specialization, grid, block and execution order.

| Two profiled windows | Q4_K / Q5_K control | Q4_K / Q5_K permuted | Q5_K / Q6_K control | Q5_K / Q6_K permuted |
| --- | ---: | ---: | ---: | ---: |
| 32- and 16-route gate time, ms | 6.185 | 6.199 | 6.433 | 6.438 |
| 16-route down time, ms | 4.104 | 4.122 | 5.234 | 5.135 |
| Main down instructions, millions | 1,538.86 | 1,456.37 | 2,167.12 | 2,084.27 |
| Main down registers | 168 | 168 | 166 | 166 |
| Local load and store sectors | 0 | 0 | 0 | 0 |
| Mean main down issue activity | 68.49% | 64.42% | 75.10% | 73.63% |

The change avoided local traffic on Q5_K. The drop in issue activity absorbed its instruction reduction. Q6_K used the same registers and issued about 3.82% fewer instructions. The 16-route down kernel saved about 98 μs, and the two gate grids together added 5 μs. These are separate profiler measurements of only two windows per format.

Both sanitizer probes found zero errors. All 176 comparisons passed, including the six constructed distributions per layer and seed. The table below uses only real routing decisions. The ranges cover both orders and seeds.

| Gate / down | Faster comparisons | Median strip change | Control first | Candidate first | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K / Q5_K | 7/40 | +0.102% | +0.137% | +0.081% | −0.112 to +0.639% |
| Q4_K / Q6_K | 40/40 | −0.810% | −0.790% | −0.824% | −0.906 to −0.699% |
| Q5_K / Q6_K | 80/80 | −0.784% | −0.772% | −0.812% | −1.353 to −0.105% |

**Decision.** Advance only the Q6_K down path to engine testing. Both gate types won every Q6_K comparison. Pooled Q6_K median time fell by 0.794%. The median changes per seed in control-first and candidate-first order were −0.788% and −0.822% for 111, then −0.762% and −0.812% for 112. Keep Q5_K down on the existing layout.

The 3,000 Q6_K windows span 26.308 s in the v105 trace. Applying the two format-specific median changes in each order estimates **0.205 and 0.215 s** of review savings. This is about 0.13% of v105 fresh prefill. The effect is smaller than the review variability in [the preceding matched starts](LANE_DELTA.md#paired-requests). Keep v105 as the development control and v57 qualified. There is no new TTFT, cold prefill or generation measurement in this screen.

### Engine trial requirements

Select the new layout using the **down** weight type in both launchers. A Q5_K gate can feed Q6_K down. Only the 1,536-position grouped path with the quad schedule and compact down grids is eligible. Keep the width-eight and width-four grids, Q5_K down, all partial chunks, decoding and rollback unchanged. The regular gate and down kernels must use the same CUDA stream. Preserve all list capacities, input bytes, unrounded FP32 activations, output ranks and guard checks.

Verify the complete instruction set against the retained engine and the five selected v111 kernels. Compare the 1,750 unaffected and 3,000 changed window sequences separately in a full Nsight Systems trace. Recheck all routing bytes, target draws, output IDs, rendered bytes, stops, context, counters and memory. Track unprofiled prefill, TTFT and full process time across independent starts in opposite orders. A repeatable gain in the isolated interval alone does not justify a default change.

## v112 engine integration

[Paired dispatch](../src/engine.cuh) · [Gate writer](../src/quad_gate.cuh) · [Down reader](../src/compact_down.cuh) · [Instructions](../benchmarks/v112-instructions.csv) · [Reproduction](../benchmarks/README.md#v112-folded-q6-windows)

The experimental `--fold-q6` switch uses the **down tensor** to select the activation layout on both sides. Q4_K and Q5_K gates can both produce folded activations for Q6_K down. Q5_K down retains the original layout. The 1,536-position path requires six-chunk prefill, the quad gate schedule and compact down. The verifier and launchers reject the competing `--q6-blocks` option. In both layouts the gate and down launches use the same stream. The partial batches, width-eight and width-four residual grids, recurrent path, verification and rollback remain unchanged. No new buffer, persistent representation or precision change is needed.

The engine matched all 500 existing GPU kernels from v108, including all 498 from v105. The four gate kernels and one Q6_K down specialization matched the corresponding v111 fingerprints. After moving the kernels into the engine, the rebuilt strip harness again passed comparisons in both formats. Compute Sanitizer reported zero errors in both gate-store cases.

### v112 profile

[Checksums](../benchmarks/v112-checks.csv) · [Draw comparisons](../benchmarks/v112-audit.csv) · [Windows](../benchmarks/v112-windows.csv) · [Sweeps](../benchmarks/v112-sweeps.csv) · [Time by family](../benchmarks/v112-timeline.csv) · [Trace checks](../tools/session112.py)

The full review matched all 61,623,680 routing bytes and 879,547 sampling-draw bytes from v105. Output token IDs, rendered bytes, seeds, stop decisions and speculative counters matched on all four turns. For each of the 4,750 complete windows, the trace check matches the two gate grids and the paired down grid to the down format inferred independently from the unchanged width-eight grid. It also checks launch order, stream continuity, grid dimensions and counts. Early, middle and late [ten-second samples](../benchmarks/v112-periods.csv) group equivalent launch shapes under `gate32All` and `down16All`. The per-window report keeps the actual formats separate.

| Gate / down | Windows | Joined time saved, s | Gate time saved, s | Main down time saved, s |
| --- | ---: | ---: | ---: | ---: |
| Q4_K / Q5_K, unchanged | 1,750 | 0.091 | 0.046 | 0.027 |
| Q4_K / Q6_K | 1,000 | 0.102 | 0.010 | 0.087 |
| Q5_K / Q6_K | 2,000 | 0.196 | 0.014 | 0.173 |

The eligible windows fell from 26.308 to 26.010 s. The unchanged Q5_K windows also moved from 13.452 to 13.362 s. The joined interval starts at distribution and ends at the final down kernel. Gate and main down timings are component kernel sums within that interval.

| Sweep start | Unchanged windows saved, s | Q6_K windows saved, s | Outside windows saved, s | Total saved, s |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.078 | 0.140 | 0.407 | 0.624 |
| 79,872 | 0.007 | 0.096 | 0.010 | 0.113 |
| 153,600 | 0.006 | 0.061 | 0.032 | 0.099 |

Across all sweeps, 154.867 s became 154.029 s. About 0.540 s of the difference came from work outside the eligible windows. Q8 exclusive kernel time alone moved by 0.331 s. Both traces moved 22.338 GB from host to device and 185.266 GB locally. Host transfers outside kernel activity took 1.007 s and 1.010 s. These historical profiles include instrumentation and represent one run per build. Use the unprofiled same-binary comparison to decide whether to retain the switch.

### v112 paired requests

[All 40 replies](../benchmarks/v112-trials.csv) · [Process starts](../benchmarks/v112-attempts.csv) · [Run settings](../benchmarks/v112-settings.csv) · [TTFT](../benchmarks/v112-waits.csv) · [Per-round statistics](../benchmarks/v112-rounds.csv) · [Reproduction](../benchmarks/README.md#v112-folded-q6-windows)

Eight independent processes ran without profiling, with matching seeds, inputs, tool results and caps. Each workload has two control starts and two candidate starts using the same binary. Each comparison changes only `--fold-q6`. Hash checks finish before the first process. The observer records the five loaded CUDA libraries from each live PID. All 40 replies matched the recorded input and answer IDs, rendered bytes, stop behavior and task checks. Each pair matched proposal, acceptance, rollback, expert and KV counters.

| Workload and setting | Model s | Load s | Tokenize ms | Fresh prefill s | Cold TTFT s | Warm TTFT ms | Process s | Pooled tok/s | Minimum tok/s | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed control | 6.172 | 9.255 | 27.60 | 120.517 | 121.829 | 10.55 | 141.843 | 317.701 | 301.264 | |
| Fixed folded | 6.294 | 9.375 | 24.86 | 120.284 | 121.598 | 10.52 | 141.736 | 316.948 | 299.663 | |
| Review control | 5.988 | 7.631 | 114.27 | 159.202 | 160.625 | 1,665.57 | 201.157 | 193.161 | 182.225 | 149.451 |
| Review folded | 5.988 | 7.485 | 104.77 | 158.527 | 159.977 | 1,664.35 | 200.465 | 193.691 | 182.281 | 149.861 |

Load includes the model timer. Cold TTFT excludes startup. Process time covers startup through exit. Each review ran all four turns. Each fixed process evaluated the first prompt from empty state and restored the host checkpoint for five subsequent seeds. Warm TTFT is the mean for subsequent replies. Worst follow-up TTFT rose from 1,738.95 to 1,752.71 ms. Pooled rates use first-to-last visible intervals. Follow-up rates also include the wait for the first token.

| Order | Control / folded prefill s | Saved prefill s | Saved TTFT s | Saved process s | Folded minus control mean SM clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Review, folded first | 159.263 / 157.103 | 2.160 | 2.110 | 1.888 | +21.37 MHz |
| Fixed, control first | 120.461 / 120.592 | −0.131 | −0.135 | −0.083 | −3.12 MHz |
| Fixed, folded first | 120.572 / 119.976 | 0.597 | 0.597 | 0.295 | +5.91 MHz |
| Review, control first | 159.142 / 159.952 | −0.810 | −0.812 | −0.504 | −13.01 MHz |

Mean savings were 0.233 s fixed and 0.675 s on review. Both workloads favored the first process of each pair. The faster process also had higher mean SM clocks in all four pairs. In the [reverse review](../benchmarks/v112-chunks.csv), losses of 0.547 and 0.396 s in the first two sweeps outweighed a 0.133 s gain in the third. Six starts with v105 settings across three binaries spanned 0.278 s fixed and 2.288 s on review. These ranges give historical context only. The small sample cannot isolate clock, order and implementation effects. Run `python tools/sweep112.py` to recompute the differences without a clock correction.

Every review used 2,429 rounds, 2,085 accepts from 3,012 proposals and 615 rollbacks. The 4,515 visible tokens yielded 1.857 visible intervals per round, versus 4.191 fixed. Each review requested 18.774 GB of expert and 3.649 GB of KV fills. The [narrow target ranges](AGENT_ROUNDS.md#rechecking-narrow-targets-after-v112) alone contained 13.073 s of GPU work. The switch has no decode dispatch.

[Device use](../benchmarks/v112-hardware.csv) peaked at 23,488 MiB, with at least 66.58 GiB available on the host. The sampled link was PCIe Gen3 ×8. Both settings retained at least 739.71 MiB free at fixed reply boundaries and 865.71 MiB on review. The 640 MiB guard remained enabled. [Mean prefill GPU activity](../benchmarks/v112-power.csv) was 99.70–99.81% at 298.96–304.22 W. The driver flagged [software thermal slowdown](../benchmarks/v112-clock-summary.csv) in 2,147 of 2,163 prefill samples. Median clocks ranged from 1,335 to 1,365 MHz. No hardware limits were changed.

**Decision.** Keep `--fold-q6` off in the v105 control. The whole-request gains failed to repeat. The first folded process also missed 300 tok/s on fixed seed 17. Retain the implementation for combination tests only when a larger change justifies a new matched trial. v57 and v4-slim remain available. Reserve the near-250K and held-out tasks for a candidate that clears the development checks.
