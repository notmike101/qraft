# Narrow target inputs on a four-turn review

[Projection capture](../tests/capture_narrow.cuh) · [Replay](../tests/replay_narrow.cu) · [Verification costs](../tools/verification161.py) · [Reproduction](../benchmarks/README.md#v158-through-v161-narrow-inputs-and-sharing)

## v158 real verification inputs

The [v154 Systems trace](../benchmarks/v154-verification.csv) contained 944 width-one and 889 width-two target evaluations. Of 13.094 s of GPU work at those widths, the input projections occupied 1.892 exclusive seconds. Existing tests used synthetic activations. Check actual input and output words before changing the cache policy.

The diagnostic verifier runs the v147 configuration on the 192,574-token review. It records the first target evaluation at each of those widths from zero-based step 100 onward in every turn. Ordered device copies preserve raw scalar input or the producer's packed pair, then each main and auxiliary output before recurrence or RoPE. Gated DeltaNet layers 0, 18 and 38 and sparse attention layers 3, 19 and 39 cover both ends of the model. The first attempt failed a capture assertion before generation. The instrumentation now maps the per-family layer index back to the backbone index. Timing from neither capture enters the benchmark.

The second run matched the [v147 route and draw hashes](../benchmarks/v158-checks.csv), [four answers and stops](../benchmarks/v158-turns.csv). It retained 831.33 MiB free at each reply boundary. The replay matched all 776,448 FP32 results and output fences across [48 samples](../benchmarks/v158-samples.csv). All four [kernel instruction fingerprints](../benchmarks/v158-instructions.csv) matched between v147, capture and replay.

### Nsight Compute

Medians over three layers of the first turn, using [the twelve launches](../benchmarks/v158-compute.csv) after the correctness pass. One projection reads 2,048 one-byte codes and 64 two-byte scales per output row. The 12,352 recurrent rows occupy 25.297 MB of codes and 1.581 MB of scales. The 9,216 attention rows occupy 18.874 and 1.180 MB. Unique input activations add only 8 or 16 KiB. Cache-sector counters aggregate requests from all operands. L1 request bytes count repeated references.

| Width and family | L1 requests MB | L2 reads MB | DRAM reads MB | DRAM throughput | Issue active | Long scoreboard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One, recurrent | 77.47 | 27.67 | 26.95 | 88.45% | 41.13% | 76.99% |
| Two, recurrent | 132.81 | 28.76 | 26.97 | 85.61% | 36.39% | 83.11% |
| One, attention | 38.93 | 20.82 | 20.11 | 83.50% | 25.84% | 83.34% |
| Two, attention | 99.09 | 21.77 | 20.14 | 80.22% | 35.87% | 78.09% |

The long scoreboard measure describes active warps waiting for data. It cannot be added to kernel durations. In the v154 Systems trace the recurrent scalar and combined two-position projections read a logical 830.6 and 786.9 GB/s of weights per summed kernel second. The scalar attention input accounted for 240 ms summed and just 2.5 µs exclusive. Keep that path unchanged.

## v160 streaming the packed codes

**Hypothesis.** One-use packed weights can occupy cache space needed for repeatedly loaded activations. Change only how the code plane is loaded. Keep the same FP16 scales, FP32 math, warp reduction, input layout and output strides.

The first build factored shared device functions out of the production kernels. It changed three instruction fingerprints, so it never entered timing. The second kept [the test variants](../src/stream_narrow.cuh) separate and reproduced [all four production controls](../benchmarks/v160-instructions.csv). Each arm matched all captured words and fences. Each timing uses 384 launches rotating through three layers and four real turns. Two fresh processes run opposite orders, with eight warm-up passes and 24 timed passes per shape in each process. A balanced four-arm order varies the preceding kernel. We retain [all 576 intervals](../benchmarks/v160-events.csv) and [the ranges](../benchmarks/v160-summary.csv).

| Code load | One recurrent | Two recurrent | Two attention |
| --- | ---: | ---: | ---: |
| Cache globally, `__ldcg` | −0.20 / −0.19% | +0.13 / +0.11% | −0.03 / +0.14% |
| Streaming, `__ldcs` | +0.60 / +0.57% | +2.52 / +2.58% | +5.82 / +5.96% |
| L1 no-allocate | +0.58 / +0.54% | +1.90 / +1.76% | +5.57 / +5.75% |

Positive values are median paired time savings in forward and reverse processes. Streaming won 46/48 scalar comparisons and all 96 pair comparisons. Applying the per-launch median differences to the actual call counts suggests roughly 43 ms per review before overlap. The estimate is small against the 8.26 s streaming gap.

[Separate Compute replays](../benchmarks/v160-compute.csv) show recurrent pair L2 reads falling from 28.783 to 28.340 MB and attention pair reads from 21.765 to 21.521 MB. Median DRAM reads fell 0.085 and 0.018 MB. Scalar register use changed from 40 to 38. Instruction scheduling and register changes can contribute. The data do not isolate a cache hit-rate effect. Advance only streaming to the verifier.

## v161 integration

Adding `--stream-narrow` to the v147 configuration enables the [streaming code loads](../src/stream_narrow.cuh). The verifier requires packed mix, finished panels and narrow Q8. It changes width-one recurrent input and both width-two input projections when the packed producer is available. Ordinary prefill, scales, accumulation order, expert policy, sampling and state writes retain their previous paths. All 562 shared kernels matched v154. The three additions matched the v160 streaming arm by [instruction fingerprint](../benchmarks/v161-instructions.csv).

### Review under Nsight Systems

The [four-turn profile](../benchmarks/v161-profile-turns.csv) matched all 61,623,680 routed assignments and the complete [target draw log](../benchmarks/v161-checks.csv) against v147. The trace contains 28,320 changed scalar launches, 35,560 changed pair launches and 9,440 unchanged scalar attention launches. [Three prefill sweeps](../benchmarks/v161-sweeps.csv) again moved 22.338 GB H2D, with 1.015 s of copies outside kernels. The clocks and overlap differ between captures.

| Review interval, seconds | v147 | v161 | Saved |
| --- | ---: | ---: | ---: |
| Changed scalar and pair kernels, summed | 2.049 | 2.023 | 0.025 |
| Same kernels, exclusive | 1.887 | 1.868 | 0.018 |
| All width-one GPU busy time | 5.994 | 5.990 | 0.004 |
| All width-two GPU busy time | 7.076 | 7.035 | 0.042 |
| Both widths, host target ranges | 15.227 | 15.099 | 0.128 |

These [kernel intervals](../benchmarks/v161-verification.csv) and [target ranges](../benchmarks/v161-targets.csv) are nested. Exclusive time counts intervals with a single kernel active. Neither the change in host ranges nor in total GPU time can be attributed entirely to the streaming loads.

### v161 matched requests

Eight independent unprofiled starts used the same executable. Each fixed process opened with 150,000 tokens and produced six replies. Each four-turn review started with 192,574 tokens across 74 files and finished at 199,194 occupied. Cold TTFT uses the request timer. Whole process includes model loading and teardown. Streaming pools first-to-last visible intervals. Follow-up rates include waits for the three tool responses.

| Metric | Fixed control | Fixed v161 | Review control | Review v161 |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 9.033 | 8.958 | 7.436 | 7.364 |
| Tokenization, ms | 24.944 | 26.858 | 94.252 | 105.916 |
| Fresh prefill, s | 117.606 | 117.634 | 154.372 | 154.098 |
| Cold TTFT, s | 118.915 | 118.942 | 155.793 | 155.519 |
| Warm TTFT mean, ms | 10.522 | 10.526 | 1,668.863 | 1,660.970 |
| Warm TTFT worst, ms | 10.618 | 10.620 | 1,754.459 | 1,742.023 |
| Whole process, s | 138.819 | 138.584 | 196.294 | 196.003 |
| Pooled visible tok/s | 316.715 | 317.138 | 193.217 | 193.941 |
| Slowest reply, tok/s | 299.788 | 301.778 | 182.213 | 182.469 |
| Follow-ups with waits, tok/s | — | — | 149.460 | 150.068 |
| Minimum reported free MiB | 707.332 | 707.332 | 831.332 | 831.332 |

Positive savings favor the candidate. Clocks and energy cover the observed prefill polling window. They are sensitive to start order and thermal conditions.

| Pair in execution order | Prefill control → test, s | Saved prefill / TTFT / process, s | Mean SM MHz | Board kJ |
| --- | ---: | ---: | ---: | ---: |
| Review, candidate first | 154.168 → 152.108 | +2.060 / +2.056 / +1.962 | 1,329 → 1,355 | 45.10 → 44.80 |
| Fixed, control first | 117.908 → 117.935 | -0.027 / -0.026 / +0.119 | 1,318 → 1,316 | 34.01 → 34.12 |
| Fixed, candidate first | 117.305 → 117.334 | -0.029 / -0.028 / +0.352 | 1,326 → 1,326 | 34.10 → 33.96 |
| Review, control first | 154.577 → 156.088 | -1.511 / -1.507 / -1.381 | 1,326 → 1,311 | 45.22 → 45.28 |

[Every request](../benchmarks/v161-trials.csv) · [Process records](../benchmarks/v161-attempts.csv) · [Thermal samples](../benchmarks/v161-clocks.csv) · [Power windows](../benchmarks/v161-power.csv) · [Verification widths](../benchmarks/v161-rounds.csv)

### Verification and decision

The launcher initially checked the finished-panel prerequisite before preset expansion and stopped before inference. Moving this check after expansion preserved the same prerequisite. All eight subsequent processes completed. Across 40 replies, seeds, IDs, answer bytes, stops, expert and KV requests, verification widths and acceptance counts matched. Each review committed 4,515 visible tokens in 2,429 rounds with 2,085 of 3,012 proposals accepted, 615 rollbacks and no fallbacks. The pooled streaming measure uses 4,511 first-to-last intervals per review. Average drafting took 2.703 s and verification 20.427 s.

| Time saved, ms | Width one verification | Width two verification | Wider verification | First to last visible |
| --- | ---: | ---: | ---: | ---: |
| Review candidate first | +27.457 | +78.463 | +36.608 | +151.544 |
| Fixed control first | −0.118 | +5.149 | −5.411 | −1.370 |
| Fixed candidate first | +0.754 | +8.373 | +8.581 | +19.240 |
| Review control first | −5.025 | +33.560 | −3.128 | +22.605 |

All eight paired review replies streamed faster. Review generation improved from 193.115 to 194.376 tok/s and from 193.320 to 193.507 tok/s. Follow-ups with waits improved from 149.404 to 150.385 and from 149.517 to 149.752. Width-two verification improved in every pair. Width one and the wider controls moved in both directions. The first review also gained 36.6 ms in unchanged wider rounds, a reminder that session-level variation matters.

Candidate fixed starts pooled 316.752 and 317.524 tok/s, with 12/12 replies above 300. The reverse control missed once at 299.788. Peak device use stayed at 23,521 MiB fixed and 23,397 MiB review. [Clock records](../benchmarks/v161-clock-summary.csv) show software thermal slowdown in 1,045 of 1,052 candidate prefill samples. The first review control recorded one hardware thermal sample. Hardware protections were unchanged.

**Retain the opt-in switch for a combined test.** The review mean gained 0.723 tok/s, about 0.37%. The reverse review took 1.381 s longer through exit, with 1.511 s more spent in unchanged prefill. The first pair ran at a higher candidate SM clock during prefill. These measurements give no reason to credit the switch with reducing prefill. Preserve v147 as the development control and v57 as the qualified build. The next test pairs these loads with [ten chunks](TEN_CHUNKS.md#v154-matched-requests) before any independent qualification.

## v170 expert gate and up projections

[Review check](../benchmarks/v170-turns.csv) · [Captured rows](../benchmarks/v170-samples.csv) · [Instructions](../benchmarks/v170-instructions.csv) · [CUDA events](../benchmarks/v170-events.csv) · [Nsight Compute](../benchmarks/v170-compute.csv) · [Reproduction](../benchmarks/README.md#v170-expert-load-policies)

The [v161 Systems trace](../benchmarks/v161-verification.csv) places 709 ms in width-one `singleGate` and 854 ms in width-two `tiledGate` outside concurrent GPU kernels. The v161 streaming loads helped narrow Q8 projections. Would the same treatment for the packed Q4_K and Q5_K codes help these two expert kernels?

Capture the first verification of each width at or after round 100 in each turn of the frozen review. Save the original slot indices, peers, inputs, addressed gate and up weights and the 4,608 active output words per position per layer. Capture paired outputs after the cold stream rejoins. The [route and draw logs](../benchmarks/v170-checks.csv) match v161 exactly. All four replies match the reference IDs, bytes, EOS and rollback counts. The smallest reported free allocation margin was 827.33 MiB. Exclude the capture run from timing.

Each replay reconstructs the selected planes at the original stride. It keeps the ten cold positions from the side stream and poisons the outputs the main stream owns. It checks all 3,830 main-stream routed positions, including 457 pairs, plus 480 shared results and the retained cold positions. All four arms matched 2,211,840 FP32 words each. Compute Sanitizer memcheck reported zero errors. All four original kernel fingerprints match v161. Only the packed 32-bit code loads change in the variants. The Q5_K high byte, headers, shared weights, math and output order stay fixed.

Each event covers six launches of the 40-layer gate graph. Exclude the four warm-up passes. Balance four arms over 16 passes and reverse both sample order and within-pass order in a second process. Take the median per turn and average the four medians for each width and order. Positive percentages mean longer time relative to ordinary loads.

| Positions | Order | Ordinary, ms | L2 only | Streaming | L1 no allocate |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Forward | 0.80874 | +1.21% | +0.75% | +1.43% |
| 1 | Reverse | 0.82773 | +1.37% | +0.88% | +0.69% |
| 2 | Forward | 1.32276 | +0.30% | +0.17% | +1.15% |
| 2 | Reverse | 1.32760 | +0.36% | +0.19% | +1.13% |

**Keep ordinary loads.** All 48 per-turn comparisons favored the control. Nsight Compute sampled layers 0 and 24 on the opening reply at both widths. All used 64 registers per thread with zero local load or store sectors. For one Q4_K position, streaming reduced long scoreboard stalls from 54.21% to 50.72% while L2 reads rose from 393,387 to 393,984 sectors. At two Q5_K positions those stalls increased from 48.32% to 49.94% and reads rose from 802,978 to 820,368. A single profiled launch does not establish a benefit across the graph. The replay excludes the fill, cold kernel, down projection, verification state and sampling. There is no evidence here for a PCIe or request improvement. No verifier option was added.
