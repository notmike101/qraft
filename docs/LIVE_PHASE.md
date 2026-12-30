# Phase-specific expert retention in a live review

[Reproduction](../benchmarks/README.md#v201-live-phase-aging) · [GPU replay](GATE_INPUTS.md#v199-and-v200-gpu-lookup-replay) · [Earlier row aging](EXPERT_INTERSECTIONS.md#v128-row-aging-with-separate-cold-gates)

## What changes

The [GPU replay](GATE_INPUTS.md#lookup-cost) predicted that adding phase history to row aging would avoid 716 expert fills versus control and 135 versus row aging alone. The practical question is whether faster tool ingestion offsets any extra work in target verification, especially early in a response.

All three arms use the v147 eight-chunk prefill schedule, the same 8,243 physical expert slots and all eight selected experts per layer and position. The model, draft, history, feedback rules, calibration, target sampler, seeds, caps and rollback behavior are fixed. The policies differ in how they update eviction scores.

| Mode | Update |
| --- | --- |
| Control | Credit every assignment and decay once per batch. |
| Row aging | Credit each active expert once and decay by 0.999 raised to the number of rows. |
| Blend | Apply row aging to global heat and the current phase's heat. Sum the two scores to choose an inactive victim. Freeze the other phase's heat. |

The [CUDA implementation](../src/residency.cuh) uses the same lookup body for ordinary and phase-aware dispatch. The new kernels cover a scalar, a pair and larger verification groups. Read phase heat before route selection and the demand barriers. Include every verified draft position, even if the sampler subsequently rejects it. Never evict a currently selected expert. Physical slots stay shared across phases.

The [engine](../src/engine.cuh) allocates two FP32 arrays of 40 × 256 values (80 KiB total) only when enabled. Initialize both from the current bank prior at entry to decoding. Graphs always address the first array. On the target stream, exchange the two arrays before processing a tool input and again after committing the final known positions. This costs six small device kernels in the four-turn case. The final group can be a full eight rows, and its graph may also serve verification. Inferring the phase from width or whether the head runs would misclassify some batches.

The [instruction check](../tools/isa201.py) found all 577 prior SM86 fingerprints unchanged, plus exactly three phase lookups and the initialization and exchange kernel. The [inventory](../benchmarks/v201-instructions.csv) includes all four additions. The feature requires an explicit agent-mode opt-in with row aging, known inputs, cold gates and zero locked slots. The ordinary dispatch, earlier releases and 640 MiB guard remain in place.

## Live diagnostics

One fresh diagnostic per policy includes the route audit and post-turn draw reconstruction. Timing analysis excludes these runs. The [validator](../tools/live201.py) checks ordered expert IDs before remapping, every draft draw, all visible IDs and bytes, EOS, target and draft settings, all four task checks and feedback, capacity and all 160 layer and turn miss counts per policy. A separate directory snapshot between tool input and verification checks the phase split. The first eight batches per phase are reconstructed from the measured route stream. They are not sampled PCIe bytes.

All three diagnostics matched [the predicted counts](../benchmarks/v198-phase.csv) at all 480 layer and turn combinations, including the split between tool inputs and verification. The [live records](../benchmarks/v201-layers.csv) show 17,225,211,904 bytes of assigned expert capacity per run. Each control route record, including miss metadata, matched the original v126 file. The [ordered ID fingerprint](../benchmarks/v201-proofs.csv) matched across policies even though miss metadata changed. All four task checks passed. Elapsed time in the tool adapter varied, so compare the checks and returned text separately from the tool timer.

| Policy | Fills by turn | Fills | Requested expert bytes | First eight batches per follow-up phase, combined |
| --- | --- | ---: | ---: | ---: |
| Control | 2,197 / 2,234 / 2,319 / 2,222 | 8,972 | 18,773,786,624 | 688 |
| Row aging | 2,210 / 2,102 / 2,005 / 2,074 | 8,391 | 17,552,121,856 | 683 |
| Blend | 2,210 / 2,072 / 1,974 / 2,000 | 8,256 | 17,274,077,184 | 720 |

Blend added 13 fills on the opening reply, then removed 162, 345 and 222 across the next three turns versus control. The observed 7.99% reduction is in the engine's requested expert payload. It excludes PCIe protocol overhead, other transfers and the unchanged 445,474 KV page requests. The NVML link samples measure aggregate device traffic at sampled instants. They cannot attribute bytes to individual experts or reconstruct the complete bus traffic.

The review evaluated 192,574 opening tokens from empty state and finished at 199,194 occupied tokens. All three diagnostics produced 4,515 visible tokens over 2,429 verification rounds with 2,085 accepted proposals out of 3,012 and 615 rollbacks. The minimum reported free VRAM across diagnostic reply boundaries was 831.34 MiB.

## Clean agent runs

Run all three arms in order, then reverse that order. Each row is one independent process starting from empty state. These runs omit route capture, directory snapshots and draw reconstruction. The [per-turn records](../benchmarks/v201-trials.csv) include the diagnostics with `stage=audit`. Use only stages `a` and `b` for timing. Stream rates use the 4,511 first-to-last intervals. Follow-ups use 2,979 visible tokens divided by total time in turns 2–4, including each first-token wait. These intervals overlap.

| Order | Policy | Fresh s | Cold TTFT s | Stream tok/s | Follow-up tok/s | Mean warm TTFT ms | Process s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | Control | 158.145 | 159.564 | 192.413 | 148.712 | 1,677.0 | 200.593 |
| A2 | Blend | 158.095 | 159.511 | 192.550 | 150.110 | 1,626.6 | 199.848 |
| A3 | Row aging | 158.567 | 159.982 | 192.398 | 149.598 | 1,642.9 | 200.306 |
| B1 | Row aging | 159.067 | 160.489 | 192.400 | 149.564 | 1,645.2 | 200.879 |
| B2 | Blend | 159.522 | 160.947 | 192.429 | 149.909 | 1,631.9 | 201.375 |
| B3 | Control | 160.134 | 161.558 | 191.990 | 148.591 | 1,673.4 | 202.320 |

Cold TTFT uses the benchmark request timer. Process time also includes loading, tokenization, handshakes and exit. Control, blend and row aging averaged 7.527, 7.427 and 7.516 s for load, and 125.67, 126.14 and 128.32 ms for tokenization. The cache change begins after prefill. Attribute no fresh prefill gain to it.

| Two-start aggregate | Control | Row aging | Blend |
| --- | ---: | ---: | ---: |
| Stream tok/s, pooled | 192.202 | 192.399 | 192.490 |
| Follow-up tok/s, pooled | 148.651 | 149.581 | 150.009 |
| Mean follow-up time per session, s | 20.040 | 19.916 | 19.859 |
| Mean first-token wait across follow-ups, ms | 1,675.2 | 1,644.1 | 1,629.2 |
| Mean bulk tool-input time per session, ms | 4,955.3 | 4,862.1 | 4,817.4 |
| Mean verification time per session, ms | 20,623.2 | 20,598.8 | 20,589.4 |
| Slowest reply tok/s | 181.273 | 181.364 | 181.316 |
| Worst 64-interval rate, tok/s | 121.726 | 121.678 | 121.302 |
| Minimum free MiB at reply boundaries | 827.90 | 831.34 | 827.90 |

**The repeatable gain is in follow-ups.** Blend saved 186.6 and 176.2 ms versus control. The bulk tool-input intervals fell by 150.6 and 125.3 ms. All three follow-ups had shorter mean first-token waits across starts, by 25.4, 50.9 and 61.5 ms. The full stream saved only 16.6 and 53.6 ms. A 7.99% reduction in expert payload translated to about 0.91% more follow-up tokens per second and 0.15% more streaming tokens per second.

Against row aging, blend saved 67.9 and 45.8 ms on follow-ups. It cut process time by 458 ms in order A but took 496 ms longer in B. The slowest reply and worst 64-interval window were also slightly slower than row aging. Versus control, process time fell by 745 and 945 ms, including 50 and 612 ms less prefill before the policy took effect. Two starts per policy provide limited evidence about process time.

The [hardware samples](../benchmarks/v201-hardware.csv) show PCIe Gen3 ×8, peak sampled device RX and TX of 11,052,392 and 1,369,238 KiB/s across the recorded windows and at least 63.36 GiB of available system RAM. In the [clock records](../benchmarks/v201-clock-summary.csv) the median prefill GPU utilization was 100% for all six starts. Software thermal slowdown was active in 1,842 of 1,852 prefill samples. Every order A run had a median SM clock of 1,275 MHz and every order B run had 1,260 MHz. No device settings changed.

## Fixed-path check and decision

Two separate [fixed starts](../benchmarks/v201-fixed.csv) used the same v201 binary on the v147 path. This option is specific to agent sessions, so both starts left both aging flags off. Each processed 150,000 tokens from empty state, followed by five prefix hits. All 12 replies matched the reference IDs, bytes, EOS, seeds, routing counters, acceptance and rollback. The minimum reported free VRAM was 703.8984375 MiB.

| Start | Fresh prefill s | Pooled tok/s | Minimum tok/s |
| --- | ---: | ---: | ---: |
| A | 119.534 | 315.012 | 300.331474 |
| B | 120.091 | 315.470 | 300.672915 |

Across both starts the minimum was 300.331473729034 tok/s and **12/12** cleared 300. The pooled result was **315.24103704506655 tok/s**, below 316. A PowerShell log reader consumed part of one CPU core during the opening portion of start A. Keep both observations. Neither the unchanged instruction fingerprints nor this pair of runs establishes the cause of the throughput shortfall. There was no concurrent v57 comparison.

**Decision.** Retain phase aging as an opt-in research result for the four-turn workload. Defer both release types. The follow-up improvement repeated in both orders, but the fixed pooled check failed on both starts. The full session also did not consistently beat row aging. Revisit release eligibility after an independent matched fixed comparison resolves the shortfall. Keep v147 as the prefill development control, v57 qualified and v4-slim available. No near-capacity or unseen workload was used to choose this policy.

The remaining gap is substantial. At 4,511 intervals, 300 tok/s allows 15.037 s of streaming. Blend still takes 23.435 s. Removing every follow-up wait would leave about 14.971 s for 2,979 tokens, just short of 200 tok/s. Continue with large fresh-prefill projections and the narrow target path.
