# Verification time on fixed and coding prompts

[Performance goal](PERFORMANCE_GOAL.md) · [Why v179 missed the floor](SIGNED_PROMPT.md#why-the-fixed-floor-failed) · [Reproduction](../benchmarks/README.md#v180-and-v181-verification-and-gate-order)

## v180 verification traces

Two Nsight Systems captures used the same v179 executable and v147 options. Only the second added `--parity-prompt`. Each process evaluated all 150,000 prompt tokens from empty state, then generated six replies totaling 2,131 tokens. Both followed the same 507 verification rounds. The third trace is the existing v179 four-turn coding review with 4,515 visible tokens and 2,429 rounds. The [capture checks](../tools/capture180.py) compare IDs, rendered text with the fixed launcher's Windows newline encoding, stops, seeds, route traffic, KV counters and verification widths. The [unprofiled runs](../benchmarks/v179-trials.csv) remain the throughput evidence.

### Where the time went

The [round table](../benchmarks/v180-rounds.csv) clips CUDA activities to each CPU `target verify` range. In each row the first four time categories below sum to the wall interval, up to rounding. Prior work means kernels launched before this range. Copy-only time includes memory clears. Idle means no traced CUDA activity of these types. Driver calls and graph submission can occupy some of those gaps. Synchronization overlaps GPU work and is shown separately.

| Trace | Target kernel union ms | Prior work alone ms | Copy only ms | Idle ms | Verify wall ms | Inside sync ms | Idle during sync ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed control | 5,790.56 | 0 | 18.04 | 647.81 | 6,456.41 | 5,872.72 | 65.89 |
| Fixed parity | 5,781.37 | 0 | 17.98 | 644.94 | 6,444.29 | 5,862.56 | 64.99 |
| Coding parity | 20,165.69 | 89.59 | 53.01 | 2,796.52 | 23,104.81 | 20,441.66 | 228.76 |

All 504 coding rounds with carryover were scalar. Matching CUPTI correlation IDs to prior graph launches found 79.376 ms publishing accepted features and 34.449 ms rolling back state. These overlapped for 24.232 ms. The union preceded the target kernels and could overlap host submission. Removing it entirely would cover at most 90 ms of an eight-second streaming gap. Keep the state dependencies.

Both fixed traces issued 5,656,908 H2D bytes, 38,039,520 D2H and 3,125,542,912 D2D inside these ranges. These are CUDA copy records only. Mapped expert reads, demand fills and physical PCIe traffic need separate counters. No transfer policy changed.

### The second reply varied across starts

| Fixed reply | Control verification ms | Parity verification ms | Difference ms | Width 2 difference ms | Width 8 difference ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,204.60 | 1,196.72 | −7.88 | −1.75 | −3.58 |
| 2 | 1,536.89 | 1,536.71 | −0.18 | +0.31 | −2.73 |
| 3 | 1,050.50 | 1,044.73 | −5.77 | −0.52 | −0.61 |
| 4 | 836.47 | 849.24 | +12.77 | +2.96 | +5.93 |
| 5 | 1,134.50 | 1,124.96 | −9.54 | −1.99 | −5.27 |
| 6 | 693.44 | 691.92 | −1.52 | −1.31 | +0.35 |

Width eight on reply two was slower in both [unprofiled starts](../benchmarks/v179-floor.csv) relative to the historical control median. Here its kernel union fell 1.31 ms against the paired control. Reply four added 11.72 ms of GPU kernel time across widths. A single instrumented pair cannot establish a causal regression from the prefill switch. Preserve the three failed unprofiled replies. No schedule depends on the prompt or seed.

| Trace | Width | Rounds | Wall median / p95 / maximum ms | Exclusive tiledGate ms | Exclusive panelDown ms | Exclusive jointPanel ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed control | 2 | 122 | 8.77 / 9.61 / 16.67 | 122.45 | 90.37 | 133.76 |
| Fixed parity | 2 | 122 | 8.75 / 9.47 / 16.68 | 122.08 | 90.41 | 133.75 |
| Coding parity | 2 | 889 | 9.01 / 10.83 / 32.27 | 853.90 | 650.90 | 975.68 |
| Fixed control | 8 | 185 | 16.97 / 19.13 / 22.30 | 587.39 | 406.91 | 299.87 |
| Fixed parity | 8 | 185 | 16.95 / 19.08 / 22.21 | 586.12 | 405.80 | 299.47 |
| Coding parity | 8 | 76 | 19.20 / 22.09 / 24.17 | 203.90 | 165.22 | 122.79 |

The [kernel table](../benchmarks/v180-kernels.csv) assigns concurrent target kernels to a separate overlap bucket. Exclusive time measures intervals with only one target kernel running. A copy may run alongside it. The review matches the [v179 verification totals](../benchmarks/v179-verification.csv) and [individual rounds](../benchmarks/v179-targets.csv). Node tracing adds submission overhead. The 648 ms fixed idle total cannot be used as an unprofiled saving.

## v181 changing expert block order

**Hypothesis.** Running fewer of the 128 thread blocks for one routed expert before visiting the next could balance the different numbers of active peer positions. The test changes only the order of row tiles. Each 128-thread block still computes four rows. The z coordinate chooses the row band, y selects the original route and x walks the band. The control uses one band. The test uses 4, 16 or 64 blocks per band. All arms perform the same FP32 reductions and write the original slots.

The [diagnostic](../tests/gate_tiles.cu) restores the 150K prefix and advances 24 or 96 positions before capturing all 40 layers. Width two uses the short gate. Widths four, six and eight use packed activations prepared before timing. All 4,608 active FP32 outputs per position per layer must match after poisoning, including the shared expert. The four [control instruction fingerprints](../benchmarks/v181-instructions.csv) match v179. This test isolates resident gate work and omits demand fills, prefill and generation.

### Timing and memory

The first two processes used 232 slots and produced 1,024 samples. They did not log a free-memory check for each graph group. I stopped the first Compute attempt when system telemetry reached 447 MiB free during the profiler's full-model backup. It supplied no usable counters. The [revised test](../tests/striped_gate.cuh) reserves another 512 MiB during setup, checks the 640 MiB guard and saves each of four sampled layers in host RAM. Full model allocations leave scope before Compute replays the four layers one at a time. The guarded runs used 226 slots. The [minimum recorded margin](../benchmarks/v181-margins.csv) was 1,073.33 MiB free across both timing processes and the profiler. Production settings did not change.

The [timing file](../benchmarks/v181-times.csv) preserves all 2,048 samples. Compare each of runs 2 and 3 separately at each offset and format. Each cell takes the median of eight CUDA event samples per arm, alternating forward and reverse order. Each event covers three graph replays of one weight format. Values are the median percentage change across eight cells with the number faster in parentheses. Negative is faster.

| Verification width | 4 blocks | 16 blocks | 64 blocks |
| ---: | ---: | ---: | ---: |
| 2 | +2.50% (1/8) | +1.33% (1/8) | +0.70% (4/8) |
| 4 | +2.68% (0/8) | +0.97% (3/8) | −0.95% (5/8) |
| 6 | +0.16% (3/8) | −1.27% (8/8) | −1.10% (7/8) |
| 8 | −0.86% (5/8) | −2.02% (6/8) | −1.21% (7/8) |

The initial width-eight, 64-block result was faster in all eight cells. The guarded repeats ranged from −2.58% to +0.14%. At width six, 16 blocks improved all guarded cells but two of the original eight regressed. At width two there was no consistent benefit.

### Nsight Compute and decision

The [16 launches](../benchmarks/v181-compute.csv) cover the first matching layer of each format at offset 24 and widths two and eight. At width eight, Q5_K with 64 blocks cut DRAM reads from 52.83 to 50.89 MB and long-scoreboard stalls from 52.94% to 47.49%. Q4_K reads fell from 62.34 to 61.52 MB while those stalls rose from 31.37% to 33.48%. All four of these kernels used 64 registers per thread. Single-launch counters cannot establish the speed of a complete reply.

Weighting per-layer medians by 24 Q4_K and 16 Q5_K layers gives 0.79–1.44% less gate time at width eight. Applying that fraction to exclusive gate time in v180 gives **4.66–8.44 ms per six fixed replies, 0.99–1.80 ms on the second and 1.62–2.93 ms on the entire review**. This assumes the resident replay transfers directly to live routes. The second reply needed 7.41 and 14.86 ms to reach 300 tok/s in the two unprofiled starts. Keep the experiment out of dispatch. It offers too little recovery to justify another full comparison on its own. No change to the qualified release or development control.
