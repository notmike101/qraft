# Joining draft operations for long coding sessions

[Run it](../benchmarks/README.md#v223-long-context-benchmark) · [Previous tail study](TAIL_SWEEP.md) · [Frozen history protocol](QUALIFICATION.md) · [CUDA implementation](../src/draft_join.cuh)

## What changed

v222 missed the 300 tok/s floor by 3.94 ms on a 127-round reply. The hypothesis was that saving about 31 µs per verification round in the proposer could recover this margin while retaining the full target and its rejection logic. The [v222 prefill schedule](TAIL_SWEEP.md) stays enabled. No change to the ordinary CLI, original v57 defaults, model precision, target RNG, adaptive policy, number of experts or context limits.

`--join-draft` requires `--stage-draft`. Each DFlash2 step has five layers, each with attention and MLP residual updates. The first nine updates now run inside the following RMS operation. The last convolution still updates every row. Each lane keeps its eight FP32 values through normalization. The new reduction omits XOR steps that added zero lanes to nonnegative squared sums, while preserving the order of the contributing additions. The output uses a separate scratch plane so a neighboring token can still read the previous projection.

Rotary normalization uses 128 active threads. During publication, only the heads belonging to accepted positions write directly to persistent KV. Rejected rows never enter the live draft history. The target journal, commit, rollback and attention frontier follow the same paths. The draft still proposes seven positions at most. The target scores all 248,320 vocabulary rows.

## Validation before timing

The first build (`0fe2ae9ce94cc8095af2920afd3d15cc87400c19b2adfd968778a0e4a4608b60`) failed the residual-state comparison at index 257 of 2,048. It never ran the model. The reference's SM86 instructions round the first product, conditionally apply a fused second tap, then add the residual. The corrected version explicitly rounds the first multiply and final addition. Keep that failure as part of this experiment. The rejected build is not a separately recoverable source revision.

The corrected [binary fingerprint](../benchmarks/v223-checks.csv) was frozen at 02:50 Central on Dec 30. The [standalone test](../tests/draft_stage.cu) compared 2,605,056 outputs bit for bit including signed zero, 1–8 rows and high offsets, checking the entire preceding and following KV storage for changes. Compute Sanitizer memcheck reported zero errors. Five native CPU tests passed. [Disassembly fingerprints](../benchmarks/v223-instructions.csv) verified every one of 591 existing kernels, plus four new specializations. No change to the hardware settings.

Nsight Systems replay matched all [61,623,680 routing bytes and 879,547 draw audit bytes](../benchmarks/v223-checks.csv), including [four review turns](../benchmarks/v223-audit.csv), IDs, rendered text and stops. The [tail transfer check](../benchmarks/v223-traffic.csv) still finds zero post-sweep weight copies. See [sweep intervals](../benchmarks/v223-sweeps.csv), [grid counts](../benchmarks/v223-shapes.csv), [verification rounds](../benchmarks/v223-targets.csv) and [exclusive kernel time](../benchmarks/v223-verification.csv). The device code change is confined to the draft. Nsight Systems identifies the affected calls on the application timeline. This experiment did not require a new Nsight Compute counter campaign.

## Timing gates

The full configuration cleared all six overnight timing thresholds. Keep it as an opt-in preview on this workstation. The v147 control is the previous prefill preview. Use [v57](https://github.com/notmike101/qraft/releases/tag/v0.57.0) as the stable rollback.

| Gate | v57 matched | v147 matched | v222 matched | v223 | Required |
|---|---:|---:|---:|---:|---:|
| Fixed fresh prefill, s | 159.149 | 118.739 | 116.942 | 116.728 | ≤118 |
| Review fresh prefill, s | 213.117 | 159.188 | 155.364 | 154.445 | ≤155 |
| Fixed pooled tok/s | 314.947 | 316.304 | 317.866 | 317.766 | ≥316 |
| Slowest of 12 fixed replies, tok/s | 299.126 | 299.022 | 301.439 | 301.403 | ≥300 |
| Review pooled tok/s | 186.648 | 192.579 | 193.723 | 194.003 | ≥190 |
| Follow-ups incl. first-token waits, tok/s | 143.560 | 148.831 | 149.404 | 149.777 | ≥148 |

The two 150,000-token openings took 116.749 and 116.707 s. The 192,574-token review took 153.706 and 155.183 s. One review exceeded the threshold individually. The gate uses the mean. Generation exceeded 98% of matched v147 on all three pooled metrics. The separate stretch objectives of 115/150 s and 195/150 tok/s remain open.

The candidate saved 42.421 and 58.673 seconds of prefill versus freshly measured v57. Against the original published v57 means of 155.853 and 209.550 s, the reductions are 39.125 and 55.105 s. Keep these comparisons separate. The full fixed process averaged 138.120 s against 180.406 for matched v57 and 139.910 for v147. Review averaged 196.384 s against 255.919 and 201.240 s.

The measures do not establish a speedup from the new flag alone. Versus the same executable running v222, fixed process time **increased** 0.040 and 0.220 s. The review saved 1.651 s in one order and lost about 0.225 s in the other. This draft-only change has no direct way to speed up prefill. Treat the opening differences between these two arms as variation. The repeatable gain over v57 and v147 belongs to the complete configuration. Keep the v222 switch set available as a direct control.

## What the profile explains

[Producer counts](../benchmarks/v223-producers.csv) dropped by 70,015 launches across the complete trace including offline auditing. Across the 1,919 live CPU draft ranges, the affected kernels fully contained inside those ranges fell from 80,554 to 53,708 calls and from 257.341 to 190.071 ms summed time. Live draft range wall time fell from 2,660.130 to 2,612.132 ms. Some publication overlaps other work. The measured ranges and the kernel sums cannot be added together.

The [unprofiled comparison](../tools/join223.py) against v222 saved an average 15.34 ms in the draft on fixed, but verification took 17.82 ms longer. On review, draft work fell by 60.39 ms and verification increased by 26.76 ms. The combined configuration still delivers 4.191 visible intervals per verification on fixed and 1.857 on review. Acceptance was 83.54% and 69.22%. That difference remains the main reason to investigate stronger causal proposals and cheaper narrow verification.

## Variability and resources

| Measurement | Fixed | Review |
|---|---:|---:|
| Fresh prefill sample SD, s | 0.030 | 1.044 |
| Process time sample SD, s | 0.112 | 1.389 |
| Per-start pooled speed sample SD, tok/s | 0.002 | 0.076 |
| Average model load, s | 9.162 | 7.507 |
| Average tokenization, ms | 27.300 | 96.277 |
| Average cold TTFT after load, s | 118.032 | 155.862 |
| Mean subsequent TTFT, s | 0.0105 | 1.676 |
| Minimum reported free MiB | 715.898 | 853.898 |
| Sampled prefill SM MHz, v57 / v147 / v223 | 1385 / 1307 / 1284 | 1370 / 1282 / 1265 |
| Sampled prefill board kJ, v57 / v147 / v223 | 45.55 / 34.05 / 33.54 | 61.07 / 45.57 / 44.31 |

Across candidate prefills 3,419 of 3,442 samples reported software thermal limits and three reported hardware thermal limits. The peak sampled core temperature was 77.94 °C. PCIe ran at Gen3 ×8 under load. All runs kept the 640 MiB reply-boundary guard. Mean sampled RX on review fell by 58.34 GB versus v57, but by 4.19 GB versus v222 with opposite signs across starts. There is no reliable additional PCIe claim for the draft join. The [explicit tail transfer reduction](TAIL_SWEEP.md#where-the-time-went) was already present on v222.

Compared to v147, fixed saved 1.171 and 2.410 seconds through process exit. Review saved 5.966 and 3.746 seconds. Against matched v57 those savings were 41.743 and 42.830 seconds for fixed, 60.620 and 58.451 seconds for review. Clock differences, measurement overhead and a sample of two limit precision.

## Task results

All 30 launches completed and all 144 turns matched their controls. Across all 34 distinct turns the [public checks](../tools/join223.py) also match v222 for inputs, IDs, rendered bytes, verdicts, stops, proposals, accepted counts, rollback, miss counts and logical transfers. No task failures were repaired or omitted.

| Workload | Initial → final occupied | Process s, v57 → v223 | Pooled tok/s, v57 → v223 | Follow-up tok/s, v57 → v223 | Matched checks |
|---|---|---|---|---|---|
| Coding review | 192,574 → 199,194 | 255.92 → 196.38 | 186.65 → 194.00 | 143.56 → 149.78 | 4/4 cues |
| Async batch | 194,007 → 194,514 | 228.80 → 170.57 | 288.15 → 290.12 | 130.46 → 131.72 | 3/4, failed two-file edit |
| Mail | 195,398 → 195,941 | 229.91 → 171.31 | 269.41 → 267.74 | 112.20 → 111.74 | 4/4 |
| Ledger | 251,669 → 253,404 | 301.95 → 224.41 | 193.60 → 196.61 | 149.37 → 151.78 | 3/6, failed initial and revised suites |
| Rollout | 248,830 → 251,539 | 301.40 → 225.34 | 211.84 → 219.72 | 160.62 → 166.34 | 3/6, failed inspection, diagnosis and handoff |
| Hot experts | 251,633 → 256,318 | 315.13 → 239.19 | 183.47 → 189.01 | 127.79 → 135.91 | 2/4, failed timing and reproduction cues |

Mail generation fell 0.62% and follow-ups fell 0.41% against v57. Full mail session time still fell by 58.60 s. The two independent investigations were introduced for v221 and repeated here without adapting to their answers. They count as replications for v223. The 12 fixed replies all reached EOS. The slowest was seed 17 of the first start. The slowest review reply was the initial 1,536-token turn at 182.73 tok/s. The checks measure agreement with these specific tasks. They cannot establish general coding ability.

## Method and evidence

Run `python tools/decision221.py --join` and `python tools/join223.py` for the gates, cross-study checks and per-order differences. The first script reports any timing failure without dropping the affected row. [Attempts](../benchmarks/v223-attempts.csv) list PID, relative start, duration and status. [Trials](../benchmarks/v223-trials.csv) give the per-turn timings, stops, fingerprints, committed lengths and verdicts. [Work](../benchmarks/v223-work.csv) records verification and publication costs, miss counts, capacity and relocation. [Summary](../benchmarks/v223-summary.csv) includes load, tokenization, TTFT, variability, minimum free bytes converted to MiB and acceptance. Blank standard deviations indicate a single observation. [Clocks](../benchmarks/v223-clocks.csv) and [power](../benchmarks/v223-power.csv) cover sampled prefill windows. [Resource estimates](../benchmarks/v223-resources.csv) integrate sampled RX/TX across the process. Those estimates include other device activity. Use the CUPTI records for explicit H2D, and logical miss counts for demand.

All timing starts were independent and unprofiled. Each fixed process performed one empty-state evaluation and five prefix hits with seeds 16–21. Each coding session started from empty state, ran all turns and retained its own history and tool feedback. First-to-last generation pools visible intervals over streaming seconds. Follow-ups include first-token waits. Process time includes startup through exit. The historical full-target sampler and checkpoint stayed fixed. v57 used its original executable and protected expert count. v147, v222 and v223 used the same new executable with their respective options.

Fixed order was v57, v147, v222, v223 followed by its reverse. The four-turn review reversed that starting order. Batch and mail used two orders each against v57. Ledger, rollout and hot each had time for one matched pair. Those single comparisons cannot establish repeatability on their own. The [v222 replication](TAIL_SWEEP.md) is separate. Run `./tools/qualify.ps1 -Join` to print the laboratory plan. Exact historical replays require private inputs and executable archives. Do not substitute a new live history in these measurements.
