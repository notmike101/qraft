# Parallel preparation for the recurrent layers

[Reproduction](../benchmarks/README.md#v104-recurrent-step-replay) · [Recurrent replay](../tests/recurrent_step.cu) · [Probe kernels](../tests/prompt_taps.cuh) · [Trace attribution](../benchmarks/v103-convolution.csv)

## v104 complete recurrent step

The review has 751 full chunks and 30 recurrent layers. In v103 the 22,530 stride-one convolutions took 2.645 seconds with no other kernels active. A separate stride-three convolution shares their launch dimensions and accounted for another 0.151 seconds. Keep that second operation unchanged.

The original [stride-one kernel](../src/linear.cuh) assigns one channel per thread and advances 256 positions in order. Its 32 blocks can occupy at most 32 of the GPU's 82 SMs. The first experiment compared blocks of 128, 64 and 32 threads against 256. All computed the same 8,192 channels and updated history in place.

A second experiment used the existing [verifier preparation kernel](DIRECT_JOURNAL.md). Each head and position can read its own four taps if the projected input stays immutable and the preceding three raw rows remain available. The convolution, activation, normalization and beta/decay preparation can then run in parallel across time. Only the last position writes the new three history rows. The subsequent recurrent update still processes tokens in order. We compared the existing kernel with vector loads of four coefficients per channel and with vector loads plus four positions per thread.

### Inputs and checks

The [v90 replay files](PROJECTION_ISSUE.md) contain real packed activations and Q8 projection outputs for layers 2, 6 and 14 at positions 38,400, 116,736 and 181,248 respectively. The probe uses the original convolution, decay, bias and gate normalization tensors and computes beta/alpha from the matching model weights and packed inputs. This auxiliary projection uses the replay Q8 kernel. The initial history and state are deterministic synthetic values. Repeating a captured chunk tests history carry. Only engine trials establish parity on the actual conversation.

Every arm matched the control on two consecutive steps per capture. Each step compared 4,759,552 words including the prepared projection, untouched gate columns, beta and decay, three history rows, recurrent state and final gated result. Separate checks covered immutable raw inputs, scratch padding and buffer fences. Compute Sanitizer memcheck reported zero errors. [Five compiled instruction fingerprints](../benchmarks/v104-instructions.csv) matched the engine.

### Measurements

[All timings](../benchmarks/v104-step.csv) · [Order comparisons](../benchmarks/v104-summary.csv) · [Nsight Compute counters](../benchmarks/v104-compute.csv)

Each CUDA Graph measures eight consecutive steps, starting after input projections and ending after the output gate. The elapsed interval includes every history snapshot, preparation, grouped state update and gate. Initial input copies and graph construction are outside the events. Two independent processes reverse the sample order. Each group has its own identical control and uses 24 balanced passes per capture. A cell is one seed and capture. Lower is faster.

| Arm | Change | Faster cells / 6 | Median time change | Control first / test first | Median saving per step |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 128 threads | 5 | −0.72% | −0.67% / −0.67% | 2.46 μs |
| 2 | 64 threads | 6 | −0.78% | −0.77% / −0.73% | 2.69 μs |
| 3 | 32 threads | 6 | −0.75% | −0.62% / −0.66% | 2.56 μs |
| 5 | Existing parallel preparation | 6 | −25.28% | −25.27% / −25.25% | 85.76 μs |
| 6 | Vector coefficients | 6 | −25.30% | −25.24% / −25.16% | 85.54 μs |
| 7 | Vector coefficients, four positions | 6 | −25.34% | −25.40% / −25.44% | 86.40 μs |

Compute measured 106.144 μs for the original convolution and 14.656 μs for its preparation kernel at the median of the three captures in arm 0. Reducing the block to 64 threads left 77.58% long scoreboard stalls and just 4.54% issue activity. The existing parallel preparation kernel took 29.536 μs with 43.65% issue activity. The four-position kernel reached 24.736 μs, but the two alternatives had nearly identical complete step timings. These diagnostic kernel times exclude the history copy. The graph comparisons include it.

**Decision.** Use arm 5 in the engine trial. Its existing CUDA implementation is within 0.1 percentage point of both new parallel variants on the complete step. Scaling the replay median by 22,530 steps suggests about 1.93 seconds of review savings before changes in clocks, cache behavior and graph overhead. This estimate does not measure request latency.

## v105 integration

The [engine](../src/engine.cuh) enables parallel preparation only for full 256-token prefill batches without an active speculative journal. The [standalone verifier](../tests/spec150.cu) requires grouped delta and fresh prefill. Keep `--prompt-taps` off to restore the original dispatch. Short batches, decoding, speculative rejection and rollback keep the original paths.

The fused kernel reads the original 12,288-column Q8 projection while preparing the first 8,192 columns at a separate address. The last 4,096 gate columns remain in the original projection. Each pair of beta and decay entries is read and updated by its owning thread. Snapshotting three rows first prevents any thread from seeing a history row overwritten by the last position.

Qraft borrows 12 MiB plus 96 KiB from the idle attention partials for each step. The engine checks capacity before submitting the work. The following FFN and later attention work can reuse those addresses on the same stream once the grouped update has consumed the prepared rows. There is no new persistent allocation. The extra copy is device to device and costs 98,304 bytes per step, or 2,214,789,120 bytes over the three full review sweeps.

### Nsight Systems audit

[Compiled instructions](../benchmarks/v105-instructions.csv) · [Route and draw checks](../benchmarks/v105-checks.csv) · [Per-step intervals](../benchmarks/v105-joined.csv) · [Disjoint timeline](../benchmarks/v105-timeline.csv) · [Sweep totals](../benchmarks/v105-sweeps.csv)

All 498 GPU instruction fingerprints matched v99. The profiled four-turn conversation matched the v89 control on output bytes, target IDs, seeds, stopping points, proposal counts, acceptances, rollbacks and the free-memory checks. The 61,623,680 route bytes and 879,547 sampling-draw bytes matched exactly. The only change to prefill settings was `--prompt-taps`.

The [trace analysis](../tools/session105.py) matches four stages per recurrent step and verifies the summed durations against the separate GPU timeline. The joined time runs from the start of the first stage to the end of output gating, including gaps. It is distinct from summed stage durations. Both traces cover the same 22,530 complete steps.

| Recurrent stage | v89 s | v105 s |
| --- | ---: | ---: |
| In-place convolution / history snapshot | 2.659 | 0.038 |
| Preparation / fused parallel preparation | 0.363 | 0.708 |
| Grouped state update | 6.101 | 6.108 |
| Output gating | 0.395 | 0.394 |
| First stage through last stage | 9.516 | 7.257 |

The joined interval fell by **2.259 s**. Across the three profiled sweeps, time fell from 157.045 to 154.867 s. Both transferred 22.338 GB from host to device. Host-to-device time outside kernels moved from 1.002 to 1.007 s. Device-local copies rose from 183.052 to 185.266 GB, exactly the expected increment in every sweep. The trace comparison uses the historical v89 profile and includes profiler overhead. The following matched requests determine the decision.

### Paired requests

[All 40 replies](../benchmarks/v105-trials.csv) · [Process starts](../benchmarks/v105-attempts.csv) · [Run settings](../benchmarks/v105-settings.csv) · [TTFT](../benchmarks/v105-waits.csv) · [Per-round statistics](../benchmarks/v105-rounds.csv) · [Reproduction](../benchmarks/README.md#v105-parallel-prompt-taps)

Eight independent processes ran without profiling, with matching seeds, inputs, tool results and caps. Each workload has two control starts and two candidate starts using the same binary. Each comparison changes only `--prompt-taps`. Hash checks finish before the first process. The observer records the five loaded CUDA libraries from each live PID. All 40 replies matched the recorded input and answer IDs, rendered bytes, stop behavior and task checks. Each pair matched proposal, acceptance, rollback, expert and KV counters.

| Workload and setting | Load s | Tokenize ms | Fresh prefill s | Cold TTFT s | Warm TTFT ms | Process s | Pooled tok/s | Minimum tok/s | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed control | 9.151 | 35.50 | 121.591 | 122.903 | 10.56 | 142.684 | 317.164 | 300.660 | |
| Fixed parallel | 9.090 | 24.95 | 120.501 | 121.813 | 10.52 | 141.623 | 317.253 | 302.123 | |
| Review control | 7.497 | 99.90 | 160.211 | 161.630 | 1,667.05 | 202.290 | 193.142 | 182.104 | 149.475 |
| Review parallel | 7.400 | 99.46 | 158.465 | 159.892 | 1,664.76 | 200.556 | 193.478 | 182.257 | 149.669 |

Cold TTFT excludes model loading. Process time includes launch, loading, tokenization, all input evaluation and every reply. Warm TTFT is the mean over subsequent replies. The worst review follow-up waited 1,744.12 ms on the control and 1,743.84 ms on the candidate. Pooled generation covers first-to-last visible intervals. Follow-up throughput includes the waits and overlaps the streaming measurement.

| Order | Control / parallel prefill s | Saved prefill s | Saved TTFT s | Saved process s |
| --- | ---: | ---: | ---: | ---: |
| Review, parallel first | 160.102 / 157.321 | 2.782 | 2.766 | 2.731 |
| Fixed, control first | 121.636 / 120.555 | 1.081 | 1.084 | 1.164 |
| Fixed, parallel first | 121.547 / 120.448 | 1.099 | 1.096 | 0.960 |
| Review, control first | 160.320 / 159.609 | 0.711 | 0.710 | 0.737 |

Across both orders the candidate saved a mean **1.090 s at 150K** and **1.746 s at 192,574**. With only two pairs per workload, the size of the review improvement remains uncertain. Both settings cleared the fixed streaming gates. The streaming delta changed sign across the pairs in both workloads. The change does not affect decode dispatch.

Each review produced 4,515 visible tokens in 2,429 rounds, with 2,085 accepts from 3,012 proposals and 615 rollbacks. The review committed 1.86 visible intervals per round versus 4.19 on fixed. The candidate needs another 8.279 s of streaming savings and 5.009 s on follow-ups including waits. These budgets overlap. In the [separate diagnostic](../benchmarks/v105-verification.csv), widths one and two took 13.071 s of target time including intervals with concurrent work. No generation speedup is attributed to this change.

The [hardware records](../benchmarks/v105-hardware.csv) show peak sampled device use of 23,488 MiB and more than 67 GiB of available host RAM. Minimum candidate free VRAM at reply boundaries was 739.71 MiB fixed and 865.71 MiB on review, above the unchanged 640 MiB guard. PCIe ran at Gen3 ×8. Mean prefill utilization was 99.70–99.81% at [299.60–304.27 W](../benchmarks/v105-power.csv). [Telemetry](../benchmarks/v105-clock-summary.csv) reported software thermal slowdown in 2,158 of 2,175 prefill samples. Median SM clocks ranged from 1,350 to 1,365 MHz. No hardware protection was changed.

**Decision.** Use v105 with `--prompt-taps` as the next engineering control. Every pair improved prefill, TTFT and total process time. Leave the flag off in the default configuration. Keep v57 qualified and retain v4-slim. The combined performance gates, near-250K transfer workloads and independent task validation remain open.
