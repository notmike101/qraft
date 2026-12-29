# Signed-byte conversion in large Q8 projections

[Replay](../tests/byte_q8.cuh) · [Production kernel](../src/signed_prompt.cuh) · [Reproduction](../benchmarks/README.md#v140-through-v142-signed-q8-projections) · [Earlier issue measurements](PROJECTION_ISSUE.md)

## Why the second byte matters

The three large [v131 products](../benchmarks/v131-products.csv) cost 49.64 summed seconds in the review. Each warp accumulates four channels for 16 positions. Each lane reads a word containing four signed Q8 codes. The reference computes a rounded FP32 activation times scale and accumulates with that code in the original position order. Preserve those operations. Test only how the packed bytes reach the FP32 arithmetic.

On SM 86 with this compiler the low byte converts directly with `I2F.S8`. The **second byte** passes through a byte permutation, a signed right shift and `I2F.S16`. The third and fourth use shifts and signed byte conversions. A PTX `prmt.b32` selector of `0x9991` copies byte one and repeats its sign in the other three bytes, leaving just an integer-to-float conversion. This is exact for every signed byte, including −128. The 32-bit and 8-bit conversion instructions may have different costs.

## v140 and v141 replay

Use nine [captured model inputs](../benchmarks/v90-compute.csv) across three shapes at tokens 38,400, 116,736 and 181,248. Each variant passed the all-byte-pair test, matched all 17,301,504 FP32 outputs and preserved the fences. Both Compute Sanitizer memchecks reported zero errors. All weights and activations use the existing packed layout. Only register operations change. No new weight plane or conversion pass is required.

Each of the two executables includes the same two production control kernels verified by SM 86 instruction hashes. Within each executable, time two independent processes with reversed sample traversal. Use 24 passes in balanced order, 12 products per event. Report median percentage changes across 18 paired sample medians. Negative values indicate faster execution. The separate order columns use twelve passes per relative order. Packing is identical and outside these isolated intervals. The estimates apply each sample's change in microseconds to the actual v131 launch counts by shape and sweep.

| Test | Signed code conversion | Faster | Median | Control first / test first | Estimated review change by seed |
| --- | --- | ---: | ---: | ---: | ---: |
| 140.1 | FP32 mantissa with bias | 0/18 | +2.59% | +2.56% / +2.03% | +1.33 / +1.38 s |
| 140.2 | Sign permutation on all four bytes | 18/18 | −0.70% | −0.68% / −0.69% | −0.45 / −0.34 s |
| 140.3 | Paired integer codes through exact half subtraction | 0/18 | +3.73% | +3.71% / +3.72% | +1.87 / +2.10 s |
| 141.1 | Sign permutation on last three bytes | 2/18 | +0.70% | +0.83% / +0.78% | +0.18 / +0.42 s |
| 141.2 | **Sign permutation on second byte only** | **18/18** | **−1.32%** | **−1.26% / −1.27%** | **−0.81 / −0.69 s** |
| 141.3 | Sign permutation on middle two, signed shift on last | 2/18 | +0.77% | +0.85% / +0.79% | +0.34 / +0.39 s |

[v140 events](../benchmarks/v140-byte.csv) · [Medians](../benchmarks/v140-summary.csv) · [Estimates](../benchmarks/v140-estimate.csv) · [v141 events](../benchmarks/v141-byte.csv) · [Medians](../benchmarks/v141-summary.csv) · [Estimates](../benchmarks/v141-estimate.csv)

### Nsight Compute and instruction counts

Across [v140](../benchmarks/v140-compute.csv) and [v141](../benchmarks/v141-compute.csv), all 72 launches agreed with a [counted loop analysis](../tools/mix140.py) of their compiled instructions. The winning change reduced warp instructions from 9,760 to 9,687 at input width 2,048 and from 19,188 to 19,043 at width 4,096. The number of FMUL and FFMA instructions remained identical, 4,096 of each at 2,048 and 8,192 of each at 4,096. Both control and winner used 167 registers with zero observed local loads or stores. Mean issue activity rose from 81.05% to 81.21%. Long scoreboard stalls also rose from 5.93% to 7.44%.

The other two mixed conversions each executed only two more instructions per warp than the winner but had lower issue activity and lost in both orders. **Advance only 141.2.** Its median savings were 1.32% for the Gated DeltaNet input, 1.47% for the attention input and 1.12% for the output. Across the two separate seeds the medians were 1.37% and 1.32%. Full requests still have to absorb packing, scheduling and clock variability.

[First instruction mix](../benchmarks/v140-opcodes.csv) · [Second instruction mix](../benchmarks/v141-opcodes.csv) · [v140 fingerprints](../benchmarks/v140-replay-isa.csv) · [v141 fingerprints](../benchmarks/v141-replay-isa.csv)


## v142 integration

The opt-in `--signed-prompt` flag requires `--zip-q8` and excludes `--q8-pairs`. It selects the [new kernel](../src/signed_prompt.cuh) only for packed, single-plane Q8 prefill with 240 or 256 positions and these input × output widths.

* 2,048 × 12,288 for the Gated DeltaNet input
* 2,048 × 8,192 for the attention input
* 4,096 × 2,048 for both output projections

Each warp retains the 16-position layout, reduction and rounded FP32 operations. The kernel reads the existing packed weights and reuses the activation scratch. No allocation, expert routing, draft, target verification or rollback changes are needed. The other signed conversion experiments remain in the replay executable.

The first attempt to run the packed check parsed `packed` as a numeric seed and exited before testing. After correcting the test dispatch and rebuilding, all [18 packing and projection comparisons](../benchmarks/v142-packed.csv) matched bit for bit, including 240-position tails. The surrounding guards were intact and Compute Sanitizer memcheck reported zero errors. All 522 [existing kernel fingerprints](../benchmarks/v142-instructions.csv) matched v137. Both additions matched [the rebuilt probe](../benchmarks/v142-probe.csv) and the winning v141 instructions.

| Release executable | SHA-256 |
| --- | --- |
| spec150 | `b9b0182acccf112e518dafc90de744ad75c57539e9d827410834a8ae04efee8c` |
| mixed_bytes | `254dcac5730dd336ab62d15ac00c6c968bfab5771a00df668062efc0e98ac31c` |

### Nsight Systems

Compare the archived v131 control with a separate v142 profile of the same four-turn review. [Route and target-draw fingerprints](../benchmarks/v142-checks.csv) matched. There were 60,080 changed calls across the three traced sweeps. The rest of the prompt, setup and serving of replies stay in the unprofiled request timers below.

| Interval, seconds | v131 | v142 | Saved |
| --- | ---: | ---: | ---: |
| Gated DeltaNet input, summed | 29.772 | 29.339 | 0.433 |
| Attention input, summed | 6.648 | 6.558 | 0.090 |
| Output projections, summed | 13.219 | 13.064 | 0.155 |
| Three products, summed | 49.638 | 48.960 | 0.678 |
| All Q8, exclusive of other kernels | 71.845 | 71.144 | 0.702 |
| All kernels, union | 148.639 | 147.896 | 0.743 |
| Sweep intervals | 150.499 | 149.758 | 0.741 |

These rows overlap. Exclusive Q8 includes concurrent copies. [Per-product times](../benchmarks/v142-products.csv) count every launch, the [timeline](../benchmarks/v142-timeline.csv) partitions the three [sweeps](../benchmarks/v142-sweeps.csv) and the sweeps include time with no active kernel. The 0.678 s summed reduction was close to the lower replay estimate. Both captures transferred 22.338 GB from host to device and 185.266 GB within the GPU during sweeps. Of 3.465 s of host-to-device copies in v142, 2.456 s overlapped kernels. The exposed 1.009 s changed little from 1.006 s.

The [ten-second windows](../benchmarks/v142-phase.csv) use the demangled input width and grid together. With just the short kernel name and grid, the control would mix 4,096 × 2,048 outputs with 2,048 × 512 products. The [phase checker](../tools/phase142.py) reconciles each shape's call count and elapsed nanoseconds with the per-sweep totals before slicing by time.

| Median µs, v131 → v142 | Early | Middle | Late |
| --- | ---: | ---: | ---: |
| 2,048 × 12,288 | 1,306.7 → 1,276.2 | 1,321.0 → 1,303.4 | 1,335.1 → 1,317.1 |
| 2,048 × 8,192 | 874.1 → 862.3 | 883.3 → 872.0 | 892.6 → 881.0 |
| 4,096 × 2,048 | 435.1 → 426.1 | 439.8 → 435.1 | 444.3 → 439.5 |

The [2,429 verification rounds](../benchmarks/v142-targets.csv) included 944 at width one and 889 at width two. Those narrow rounds occupied 13.032 GPU seconds against 13.070 in v131. Their gate, down and input projections accounted for 1.793, 1.189 and 2.285 s respectively. This prefill-only switch leaves that work in place. Use independent same-binary pairs to check full requests.

### Matched requests

Eight independent unprofiled starts used the same executable. Each fixed process opened with 150,000 tokens and produced six replies. Each four-turn review started with 192,574 tokens across 74 files and finished at 199,194 occupied. Cold TTFT uses the request timer. Whole process includes model loading and teardown. Streaming pools first-to-last visible intervals. Follow-up rates include waits for the three tool responses.

| Metric | Fixed control | Fixed v142 | Review control | Review v142 |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 8.870 | 8.872 | 7.433 | 7.429 |
| Tokenization, ms | 25.172 | 24.880 | 96.793 | 96.462 |
| Fresh prefill, s | 117.697 | 117.164 | 155.054 | 153.336 |
| Cold TTFT, s | 119.009 | 118.474 | 156.473 | 154.757 |
| Warm TTFT mean, ms | 10.563 | 10.517 | 1,670.081 | 1,670.089 |
| Warm TTFT worst, ms | 10.632 | 10.574 | 1,746.245 | 1,754.234 |
| Whole process, s | 138.616 | 138.230 | 196.907 | 195.162 |
| Pooled visible tok/s | 316.270 | 316.737 | 193.246 | 193.521 |
| Slowest reply, tok/s | 301.178 | 299.329 | 182.347 | 182.470 |
| Follow-ups with waits, tok/s | — | — | 149.430 | 149.588 |
| Minimum reported free MiB | 753.332 | 753.332 | 877.332 | 877.332 |

Positive savings favor the candidate. Clocks and energy cover the observed prefill polling window. They are sensitive to start order and thermal conditions.

| Pair in execution order | Prefill control → test, s | Saved prefill / TTFT / process, s | Mean SM MHz | Board kJ |
| --- | ---: | ---: | ---: | ---: |
| Review, candidate first | 155.033 → 151.765 | +3.268 / +3.268 / +3.258 | 1,334 → 1,364 | 45.42 → 44.94 |
| Fixed, control first | 117.717 → 116.956 | +0.760 / +0.763 / +0.630 | 1,332 → 1,335 | 34.15 → 33.96 |
| Fixed, candidate first | 117.678 → 117.372 | +0.306 / +0.309 / +0.144 | 1,332 → 1,332 | 34.16 → 34.00 |
| Review, control first | 155.075 → 154.907 | +0.168 / +0.163 / +0.232 | 1,335 → 1,332 | 45.44 → 45.39 |

[Every request](../benchmarks/v142-trials.csv) · [Process records](../benchmarks/v142-attempts.csv) · [Thermal samples](../benchmarks/v142-clocks.csv) · [Power windows](../benchmarks/v142-power.csv) · [Verification widths](../benchmarks/v142-rounds.csv)

All 40 replies matched the frozen inputs, generated IDs, rendered bytes, seeds and stopping points. The review task checks passed. Each review accepted 2,085 of 3,012 proposals over 2,429 rounds with 615 rollbacks, 8,972 expert misses and 445,474 KV misses. Expert and KV payload counters stayed at 18.774 and 3.649 GB. These counters do not measure whole-link PCIe traffic. The corresponding six fixed replies accepted 1,624 of 1,944 proposals with 160 rollbacks. All reply boundaries cleared 640 MiB.

On the candidate reviews, [hardware samples](../benchmarks/v142-hardware.csv) showed PCIe Gen 3 ×8, a device peak of 23,351 MiB and at least 66 GiB of available host memory. Median prefill receive rates were 14,941 and 13,623 KiB/s, with peaks above 11 million KiB/s. Median transmit rates were 5,029 and 4,248 KiB/s. The first replies had much higher median receive rates of 1,063,525 and 936,962 KiB/s. Bursts and long quiet periods make a median rate a poor estimate of total bytes.

The three [tool follow-ups](../benchmarks/v142-waits.csv) spent a mean total of 4.941 s processing 2,088 known rows out of 5.010 s waiting for first tokens per review. The gap to 200 tok/s was 5.020 s. Even eliminating those waits entirely would leave a small deficit. Reducing known-input costs helps follow-ups, while the streaming target also requires faster verification or more committed tokens per round.

### How much did clocks matter?

Across the [eight v131 settings runs per workload](../tools/variation142.py) from v131, v133, v137 and v142, fixed prefill ranged from 117.073 to 117.717 s with a sample standard deviation of 0.224 s. Review prefill ranged from 152.851 to 155.647 s with a sample standard deviation of 0.855 s. Those controls span multiple builds and sessions. Only the within-build pairs above determine the decision.

The first review candidate ran 30.51 MHz faster on average. In the reverse pair it ran 2.54 MHz slower. The [clock summary](../benchmarks/v142-clock-summary.csv) lists 2,091 software thermal slowdown samples in 2,101 prefill polls, with no hardware slowdown or power brake observed at those polls. Mean GPU utilization was 99.7–99.8%. Keep all device protections enabled.

As a sensitivity check, suppose every part of prefill scaled inversely with the observed SM clock. Multiplying prefill time by mean MHz gives a proxy for work in that scenario. This proxy rose 0.13% in the first review and fell 0.30% in the reverse pair. It fell 0.40% and 0.27% for fixed. The polling window covers only part of prefill, and some work depends on memory or the CPU. These estimates cannot replace elapsed time. The large first review gain is particularly sensitive to clocks. Even in the reverse review, the second [sweep](../benchmarks/v142-chunks.csv) saved 0.339 s while the other two lost 0.129 and 0.043 s.

### Decision

**Keep v142 opt-in and retain v131 for development.** All four pairs improved fresh prefill, time to first token and process duration. Mean process savings were 0.387 s fixed and 1.745 s review. Fixed pooled throughput cleared 316, but seed 17 in the first candidate process reached only 299.329 tok/s. Only 11 of 12 replies cleared 300. The prefill change leaves draft and verification costs essentially intact. The small streaming differences do not establish a generation gain. Both prefill and both agent goals remain open. No v57 qualification, unseen workload or transfer-task result is claimed. The [v143 experiment](COMBINED_PREFILL.md) tested the interaction with compact attention.

## v149 signed Q8 on eight chunks

Does the v142 sign extension still save time after the v147 change to expert batching? We added only `--signed-prompt` to the eight-chunk control. Compact attention, prompt filtering and row aging stayed off. The [same executable](../benchmarks/v149-checks.csv) ran both paths. The [profile audit](../benchmarks/v149-audit.csv) and [session checks](../tools/session149.py) matched all 61,623,680 route choices, the target draws, generated IDs, rendered bytes and stops on the full review.

### Profile comparison

The [comparison script](../tools/projections149.py) checks the three sweeps of each trace, 751 complete chunks per review, and the byte counts in each matched pair. Grouping by both input width and output grid separates products with the same launch dimensions. Values below are seconds. A positive saving favors signed conversion.

| Measured interval | Six chunks v131 → v142 saved | Eight chunks v147 | Eight chunks v149 | Eight chunks saved |
| --- | ---: | ---: | ---: | ---: |
| 2,048 × 12,288 | +0.433 | 29.566 | 29.816 | −0.250 |
| 2,048 × 8,192 | +0.090 | 6.611 | 6.657 | −0.045 |
| 4,096 × 2,048 | +0.155 | 13.135 | 13.264 | −0.129 |
| Three products, summed | +0.678 | 49.313 | 49.737 | −0.424 |
| All Q8, exclusive kernel time | +0.702 | 71.339 | 72.225 | −0.886 |
| H2D outside kernels | −0.003 | 1.014 | 1.016 | −0.002 |
| Full sweep spans | +0.741 | 148.525 | 150.688 | −2.162 |

These measures overlap. [Early, middle and late medians](../benchmarks/v149-phase.csv) rose in all nine comparisons. Only 0.886 s of the 2.162 s difference falls in [exclusive Q8 time](../benchmarks/v149-timeline.csv). The traces were captured separately. The other work also slowed, so the whole change cannot be attributed to conversion. [Host transfers](../benchmarks/v149-sweeps.csv) used the same 48 copies and 22,337,993,728 bytes across the three sweeps. Use unprofiled comparisons to decide.

### v149 matched requests

Eight independent unprofiled starts used the same executable. Each fixed process opened with 150,000 tokens and produced six replies. Each four-turn review started with 192,574 tokens across 74 files and finished at 199,194 occupied. Cold TTFT uses the request timer. Whole process includes model loading and teardown. Streaming pools first-to-last visible intervals. Follow-up rates include waits for the three tool responses.

| Metric | Fixed control | Fixed v149 | Review control | Review v149 |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 9.021 | 8.912 | 7.294 | 7.432 |
| Tokenization, ms | 24.072 | 24.038 | 96.684 | 99.621 |
| Fresh prefill, s | 117.230 | 116.917 | 154.942 | 152.872 |
| Cold TTFT, s | 118.541 | 118.231 | 156.361 | 154.295 |
| Warm TTFT mean, ms | 10.537 | 10.537 | 1,665.690 | 1,666.025 |
| Warm TTFT worst, ms | 10.612 | 10.626 | 1,749.730 | 1,747.886 |
| Whole process, s | 138.418 | 138.130 | 196.744 | 194.869 |
| Pooled visible tok/s | 315.909 | 317.010 | 193.332 | 193.408 |
| Slowest reply, tok/s | 297.645 | 299.994 | 182.252 | 182.448 |
| Follow-ups with waits, tok/s | — | — | 149.620 | 149.592 |
| Minimum reported free MiB | 707.332 | 707.332 | 831.332 | 831.332 |

Positive savings favor the candidate. Clocks and energy cover the observed prefill polling window. They are sensitive to start order and thermal conditions.

| Pair in execution order | Prefill control → test, s | Saved prefill / TTFT / process, s | Mean SM MHz | Board kJ |
| --- | ---: | ---: | ---: | ---: |
| Review, candidate first | 155.101 → 151.428 | +3.673 / +3.677 / +3.580 | 1,323 → 1,354 | 45.20 → 44.56 |
| Fixed, control first | 117.390 → 117.208 | +0.182 / +0.175 / +0.064 | 1,325 → 1,324 | 33.91 → 33.87 |
| Fixed, candidate first | 117.070 → 116.626 | +0.444 / +0.446 / +0.511 | 1,330 → 1,330 | 33.99 → 33.88 |
| Review, control first | 154.782 → 154.316 | +0.466 / +0.454 / +0.171 | 1,321 → 1,323 | 45.08 → 45.03 |

[Every request](../benchmarks/v149-trials.csv) · [Process records](../benchmarks/v149-attempts.csv) · [Thermal samples](../benchmarks/v149-clocks.csv) · [Power windows](../benchmarks/v149-power.csv) · [Verification widths](../benchmarks/v149-rounds.csv)

### v149 decision

The signed path reduced measured prefill, TTFT and process time in all four pairs. Mean prefill savings were **0.313 s fixed and 2.070 s review**. The review gain fell to 0.466 s when the control ran first. The larger gain came with a 31.33 MHz clock advantage. Multiplying the two review times by their respective mean clocks changes the apparent gains to just 0.055% and 0.130% in a purely frequency-dependent model. That sensitivity check cannot establish causality. Across six [v147 starts](../tools/variation142.py) from three comparisons, the sample standard deviation of prefill was 0.246 s fixed and 1.232 s review.

**Keep v147 as the development control.** Seed 17 reached 299.994037 tok/s on the first signed start, leaving 11 of 12 fixed replies above the floor. The control missed it too at 297.644612 on the reverse start and missed 316 pooled. These results cannot isolate a generation regression from run-to-run variability. The fixed floor applies to the unrounded measurement. No independent or near-capacity qualification was attempted.

Both settings produced the same IDs, bytes, stops, 2,085 accepts from 3,012 proposals and 615 rollbacks in 2,429 review rounds. Each review requested 18,773,786,624 expert bytes and 3,649,323,008 KV bytes in generation. [Device samples](../benchmarks/v149-hardware.csv) peaked at 23,521 MiB with at least 66 GiB of host RAM available. The smallest reported fixed margin over the guard was 67.33 MiB. [Software thermal slowdown](../benchmarks/v149-clock-summary.csv) appeared in 2,081 of 2,097 prefill observations. No hardware thermal or power brake flags appeared. Leave hardware protections unchanged.

[Reproduction](../benchmarks/README.md#v149-signed-q8-on-eight-chunk-windows) · [Agent cost study](AGENT_ROUNDS.md#v150-what-can-width-selection-save) · [Restart checkpoint](PERFORMANCE_GOAL.md#resume-here)

## v167 loop unrolling

[Probe](../tests/unroll_q8.cuh) · [Timing events](../benchmarks/v167-unroll.csv) · [Paired timings](../benchmarks/v167-summary.csv) · [Nsight Compute](../benchmarks/v167-compute.csv) · [Reproduction](../benchmarks/README.md#v165-through-v167-wide-q8-replay)

The [load experiments](PROJECTION_ISSUE.md#v165-and-v166-packed-code-loads) showed how a small change in machine code can affect elapsed time. Test whether shrinking the signed-byte loop reduces register pressure enough to improve throughput, or a larger unroll can expose more independent work. Compare to the exact four-iteration signed specialization in v147 on the same nine captured samples. The second-byte sign permutation, arithmetic, launch shape and data stay fixed. Use the same 24 passes per sample in each of two opposite traversal orders. Each arm matched 17,301,504 FP32 output words and their fences. Compute Sanitizer memcheck reported zero errors.

| Requested unroll | Faster pairs | Median change | Control first / candidate first | Registers | Issue active | Long scoreboard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (control) | — | — | — | 167 | 81.68% | 6.95% |
| 1 | 0/18 | +15.017% | +14.822 / +15.180% | 148 | 72.40% | 16.38% |
| 2 | 0/18 | +4.335% | +3.943 / +4.206% | 158 | 78.89% | 10.09% |
| 8 | 6/18 | +0.034% | +0.004 / −0.009% | 167 | 81.72% | 6.88% |

Timing columns use all three shapes. The last three columns show medians for the two 2,048-input shapes from a separate profile. The 4,096-input case also lost issue activity with smaller unrolls. No local loads or stores appeared. At unroll eight both [instruction fingerprints](../benchmarks/v167-replay-isa.csv) equal the four-iteration controls exactly. Its six apparent wins demonstrate variation between equivalent launches. Keep the four-iteration signed kernel unchanged.

## v169 signed prefill with streaming verification

[Reproduction](../benchmarks/README.md#v169-signed-prefill-with-streaming-verification) · [Paired settings](../tools/trials169.py) · [Trace checks](../tools/session169.py)

The v149 test improved prefill in both orders but both arms missed the per-reply fixed threshold. The [streaming load test](NARROW_INPUTS.md#v161-matched-requests) cleared both fixed generation thresholds. Can the signed conversion save time with streaming verification enabled? Use the existing v161 executable with `--eight-chunks --stream-narrow` on both sides. Add only `--signed-prompt` for the treatment. This uses the original four-iteration loop. None of the v165–167 test kernels enter the engine.

The [Nsight Systems capture](../benchmarks/v169-checks.csv) matched the engine hash, all 61,623,680 prefill expert IDs and the complete sampling record. Every verification width and node count matched across 2,429 rounds. All [four turns](../benchmarks/v169-profile-turns.csv) retained the reference outputs with 2,085 accepts from 3,012 proposals, 615 rollbacks and zero fallbacks. The span of the [three full sweeps](../benchmarks/v169-sweeps.csv) fell from 150.927 to 149.808 s. [Summed time in the three large Q8 products](../benchmarks/v169-products.csv) fell from 50.268 to 49.418 s, including 0.550 s saved in the DeltaNet input. The [exclusive Q8 interval](../benchmarks/v169-timeline.csv) already includes these kernels. It fell from 72.701 to 71.767 s. H2D outside kernels increased from 1.015 to 1.018 s with identical transfer counts and bytes. These separately profiled observations require unprofiled confirmation.

### v169 matched requests

Eight independent unprofiled starts used the same executable. Each fixed process opened with 150,000 tokens and produced six replies. Each four-turn review started with 192,574 tokens across 74 files and finished at 199,194 occupied. Cold TTFT uses the request timer. Whole process includes model loading and teardown. Streaming pools first-to-last visible intervals. Follow-up rates include waits for the three tool responses.

| Metric | Fixed control | Fixed v169 | Review control | Review v169 |
| --- | ---: | ---: | ---: | ---: |
| Load, s | 9.091 | 9.104 | 7.614 | 7.458 |
| Tokenization, ms | 25.515 | 25.554 | 104.642 | 93.690 |
| Fresh prefill, s | 118.385 | 118.459 | 155.332 | 154.461 |
| Cold TTFT, s | 119.701 | 119.775 | 156.758 | 155.885 |
| Warm TTFT mean, ms | 10.520 | 10.507 | 1,672.579 | 1,672.796 |
| Warm TTFT worst, ms | 10.614 | 10.551 | 1,762.419 | 1,775.787 |
| Whole process, s | 139.642 | 139.622 | 197.454 | 196.415 |
| Pooled visible tok/s | 316.378 | 314.590 | 193.243 | 193.419 |
| Slowest reply, tok/s | 299.622 | 300.577 | 182.327 | 182.381 |
| Follow-ups with waits, tok/s | — | — | 149.340 | 149.454 |
| Minimum reported free MiB | 707.332 | 707.332 | 831.332 | 831.332 |

Positive savings favor the candidate. Clocks and energy cover the observed prefill polling window. They are sensitive to start order and thermal conditions.

| Pair in execution order | Prefill control → test, s | Saved prefill / TTFT / process, s | Mean SM MHz | Board kJ |
| --- | ---: | ---: | ---: | ---: |
| Review, candidate first | 153.806 → 151.646 | +2.160 / +2.166 / +2.321 | 1,334 → 1,350 | 45.04 → 44.74 |
| Fixed, control first | 118.500 → 118.180 | +0.320 / +0.326 / +0.324 | 1,310 → 1,309 | 34.19 → 34.03 |
| Fixed, candidate first | 118.270 → 118.739 | -0.468 / -0.474 / -0.283 | 1,311 → 1,300 | 34.10 → 34.07 |
| Review, control first | 156.857 → 157.276 | -0.419 / -0.421 / -0.243 | 1,306 → 1,290 | 45.47 → 45.28 |

[Every request](../benchmarks/v169-trials.csv) · [Process records](../benchmarks/v169-attempts.csv) · [Thermal samples](../benchmarks/v169-clocks.csv) · [Power windows](../benchmarks/v169-power.csv) · [Verification widths](../benchmarks/v169-rounds.csv)

### v169 decision

The first review pair had a 166.39 s gap between process exit and the next start while releases were published. This gave the control extra cooling time. Its mean prefill clock was still 16.29 MHz below the candidate. In the reverse pair the candidate clock was 15.69 MHz lower. The [sensitivity check](../tools/interaction162.py) shows a 0.20–0.94% drop across all pairs in elapsed prefill multiplied by mean SM clock. This assumes inverse clock scaling and cannot replace the actual elapsed measurements. Software thermal slowdown appeared in 1,050 of the 1,056 candidate prefill samples. No hardware thermal or brake flags appeared. [Device samples](../benchmarks/v169-hardware.csv) peaked at 23,521 MiB fixed and 23,397 MiB review in both arms.

All 40 replies matched their references on token IDs, bytes and stops. Expert and KV demand, verification decisions and rollback counts matched. Review generation remained near 193 tok/s on both sides. Both reverse pairs lost time in prefill, TTFT and full process duration. The candidate passed all 12 individual fixed checks but missed 316 tok/s pooled. The control missed an individual check. **Keep the combination experimental.** Preserve v147 as the development control and v57 as the qualified release. No new release is warranted.

## v177 and v178 combining signed conversion with folding

[Replay and methodology](../benchmarks/README.md#v176-through-v178-mixer-and-q8-replays) · [Q8 implementation](../src/parity_prompt.cuh) · [Test harness](../tests/signed_fold.cu) · [v177 comparisons](../benchmarks/v177-summary.csv) · [v178 comparisons](../benchmarks/v178-summary.csv)

The [v77 study](FOLDED_Q8.md#hypothesis) reported a 1.66% loss folding three stages in the large DeltaNet input. Reviewing [all seven arms](../benchmarks/v77-fold.csv) also revealed a 0.81% gain with four stages at 256 positions. That version used a different register layout. It reduces even and odd output columns separately, then stores a pair of adjacent results per lane. Test whether reducing the shuffle and select work this way adds to the saving from signed second-byte conversion.

The [v90 samples](PROJECTION_ISSUE.md#capturing-the-correct-projection) cover three actual Q8 inputs per sweep at 38,400, 116,736 and 181,248 tokens. Recover the unpacked input on the CPU. For every arm include packing and projection together inside the GPU timer. Folding permutes activation positions within the tile and changes the final reduction instructions. The signed conversion preserves every code. Products keep the same rounded FP32 activation times scale, code multiplication and accumulation, followed by the same XOR operand pairs in the same order. Both executables matched all six reference kernels in v147. Check every packed word, all 17,301,504 output words at 256 positions and the first 240 positions independently, including guards. Both memchecks reported zero errors.

Each executable ran twice in independent processes with opposite case order. For each of nine cases per process use 24 balanced passes and 12 pack/product pairs per event. Compare medians against the original arm in that process. Also compare the folded results against the signed-only arm, separating their own relative launch orders in [v177](../benchmarks/v177-increments.csv) and [v178](../benchmarks/v178-increments.csv).

| Candidate | Wins vs original | Median change | Range | Wins vs signed only | Median vs signed only | Estimated seconds saved by run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v177 signed only | 18/18 | −1.29% | −2.17 to −0.71% | — | — | 0.639 / 0.929 |
| v177 signed + two stages | 18/18 | −1.72% | −3.07 to −0.97% | 16/18 | −0.49% | 1.052 / 1.158 |
| v177 signed + three stages | 18/18 | −1.68% | −2.84 to −0.98% | 16/18 | −0.43% | 1.097 / 1.091 |
| v178 signed only | 18/18 | −1.23% | −1.39 to −0.67% | — | — | 0.584 / 0.636 |
| v178 four stages only | 17/18 | −0.55% | −0.67 to 0.00% | 0/18 | +0.67% | 0.264 / 0.289 |
| v178 signed + four stages | 18/18 | −1.76% | −2.08 to −1.45% | 18/18 | −0.62% | 0.875 / 0.984 |

The [v177](../benchmarks/v177-estimate.csv) and [v178](../benchmarks/v178-estimate.csv) estimates apply each sweep’s medians to its v147 projection counts. Clocks differ between sessions. The estimates cannot rank results across processes reliably. Choose the four-stage combination for integration because it beat both controls at every sampled shape and phase. Relative to signed only it saved 0.61% with signed first and 0.55% in reverse order.

[Compute](../benchmarks/v178-compute.csv) counted 2.870 billion warp instructions in the original nine projections, 2.849 billion with signed conversion and 2.815 billion with both changes. Median registers stayed at 167 and local load and store sectors remained zero. The four-stage pack increased global load sectors from 786,432 to 3,145,728. The [Systems trace](../benchmarks/v178-systems.csv) measured 6.458 versus 6.342 ms summed projection time, with 66 versus 57 µs of packing. These are single observations in fixed order. Neither profiler measures the gain over a complete request.

## v179 integrating four folded stages

[Engine implementation](../src/parity_prompt.cuh) · [Instruction audit](../benchmarks/v179-instructions.csv) · [Route and draw hashes](../benchmarks/v179-checks.csv) · [Profiled turns](../benchmarks/v179-profile-turns.csv) · [Paired packs and projections](../benchmarks/v179-packs.csv) · [GPU timeline](../benchmarks/v179-timeline.csv)

The opt-in `--parity-prompt` path in `spec150` uses the v178 signed combination for packed Q8 prefill at 240 and 256 positions. It handles 2,048 inputs to 12,288 or 8,192 outputs and 4,096 inputs to 2,048 outputs. It reuses the existing input workspace. Decode, verification, shorter tails, auxiliary projections and the default path keep their previous dispatch. The option requires `--zip-q8` and excludes `--q8-pairs` and `--signed-prompt`. The private Q8 sample recorder expects the ordinary input layout and rejects this option.

The integrated build matched all 565 v161 GPU functions and both new pack/product pairs from v178. Compare with the v147 eight-chunk schedule. Streaming narrow kernels are present in the binary but disabled on both sides. Both profiles produced identical files covering 61,623,680 opening router selections and the [draw audit](../benchmarks/v179-audit.csv) for all 4,515 visible tokens. All 2,429 verification widths and graph node counts matched. The minimum reported free memory in the candidate profile was 783.45 MiB.

### Full review trace

Pair every large projection launch with the immediately preceding kernel on its CUDA stream. Check its demangled signature, input width and launch grid. Grid dimensions alone would mix the 4,096-input output projection with a 512-input shared down projection. Include exactly 60,080 pairs per trace across the [three sweeps](../benchmarks/v179-sweeps.csv). Exclude setup, the short tail outside those sweeps and generation from the table.

| Seconds | v147 | v179 | Saved |
| --- | ---: | ---: | ---: |
| Large projections, summed | 49.313 | 49.163 | 0.150 |
| Their input packs, summed | 0.337 | 0.364 | −0.028 |
| Large projections and packs running without another kernel | 49.637 | 49.515 | 0.121 |
| All Q8 products running without another kernel | 71.339 | 71.536 | −0.196 |
| All three sweeps, wall time | 148.525 | 149.745 | −1.219 |

The rows overlap. The sole-kernel rows include simultaneous copies and exclude portions with any second kernel. The raw timestamps include slight overlap between consecutive same-stream launches, 4.12 ms and 3.68 ms summed. Keep these intervals separate from positive gaps. A single pair of profiles gives no firm latency conclusion. The unchanged routed gate and down paths also took 0.529 s longer together in v179. Use unprofiled starts in both orders to decide.

### v179 paired requests

[Run order and attempts](../benchmarks/v179-attempts.csv) · [All 40 replies](../benchmarks/v179-trials.csv) · [Sweep intervals](../benchmarks/v179-chunks.csv) · [Verification widths](../benchmarks/v179-rounds.csv) · [Reproduction](../benchmarks/README.md#v179-four-stage-signed-q8-prefill)

Run eight unprofiled independent starts on the same executable. Toggle only `--parity-prompt`. Keep the eight-chunk v147 settings, all input tokens, tool feedback and sampling. Fixed evaluates 150,000 tokens followed by six replies. Review starts with 192,574 tokens and reaches 199,194 occupied positions over four replies. Each control and candidate generated identical IDs, rendered bytes and stops for its workload.

| Order | Task and arm | Fresh prefill s | Cold TTFT s | Through exit s | Stream tok/s | Follow-ups tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Review candidate | 151.548 | 152.999 | 193.761 | 193.30 | 149.59 |
| 2 | Review control | 155.869 | 157.304 | 197.934 | 193.10 | 149.28 |
| 3 | Fixed control | 118.515 | 119.837 | 139.626 | 316.78 | — |
| 4 | Fixed candidate | 118.048 | 119.368 | 139.302 | 310.59 | — |
| 5 | Fixed candidate | 117.503 | 118.818 | 138.934 | 316.17 | — |
| 6 | Fixed control | 118.320 | 119.634 | 139.577 | 316.70 | — |
| 7 | Review control | 156.252 | 157.673 | 198.340 | 192.83 | 149.30 |
| 8 | Review candidate | 156.291 | 157.715 | 197.971 | 192.67 | 149.03 |

Cold TTFT starts at request entry. Process time includes setup, all turns and exit. Stream rates use visible intervals from first to last. Follow-ups include tool input evaluation and the first-token wait. Means use the two processes per setting. Rates below pool intervals or visible tokens over time.

| Metric | Fixed control | Fixed candidate | Review control | Review candidate |
| --- | ---: | ---: | ---: | ---: |
| Load s | 9.088 | 9.299 | 7.583 | 7.494 |
| Tokenization ms | 24.74 | 26.89 | 123.79 | 106.10 |
| Fresh prefill s | 118.418 | 117.776 | 156.060 | 153.919 |
| Cold TTFT s | 119.735 | 119.093 | 157.488 | 155.357 |
| Later TTFT mean / worst ms | 10.52 / 10.58 | 10.54 / 10.73 | 1,671 / 1,747 | 1,669 / 1,747 |
| Through exit s | 139.601 | 139.118 | 198.137 | 195.866 |
| Stream tok/s | 316.739 | 313.359 | 192.964 | 192.982 |
| Worst reply tok/s | 301.340 | 289.503 | 181.893 | 181.803 |
| Worst 64 intervals tok/s | 222.84 | 164.84 | 121.79 | 121.66 |
| Follow-ups tok/s | — | — | 149.292 | 149.308 |

The fixed opening saved 0.467 and 0.817 s. Most of that came before position 79,872. Review prefill saved 4.320 s then lost 0.039 s. Through exit the review saved 4.173 and 0.369 s. The candidate’s [mean prefill SM clock](../benchmarks/v179-power.csv) differed from its paired control by +34.65 MHz and −9.69 MHz on review, −2.19 and −1.45 MHz on fixed. Ten v147-setting starts across v147, v148, v149, v154 and v179 show sample standard deviations of 1.159 s on review and 0.597 s on fixed. This variation limits the effect we can attribute to the kernel.

The [clock samples](../benchmarks/v179-clock-summary.csv) showed software thermal slowdown in 2,101 of 2,115 prefill observations. Cumulative hardware thermal counters advanced 0.480 s across those windows. Keep hardware protections intact. The minimum free memory at reply boundaries was 707.33 MiB fixed and 831.33 MiB review on both paths. Available host RAM stayed above 64 GiB. [Sampled PCIe peaks](../benchmarks/v179-hardware.csv) reached 11,097,656 KiB/s RX and 1,386,914 KiB/s TX. The review requested 18.774 GB in expert weights and 3.649 GB in KV per start on both settings. These are logical requests. The [profiled sweep transfers](../benchmarks/v179-sweeps.csv) also matched v147 in bytes and counts.

### Why the fixed floor failed

The [per-reply audit](../benchmarks/v179-floor.csv) compares the two candidate starts with 12 v147-setting starts from six studies. It checks the identities, accepted tokens and rounds at each width, rollbacks and transfer demand. The timing margin is the budget for 300 tok/s minus measured first-to-last time. Compare each seed only with its matching reference seed.

* Seed 17 produced 483 tokens. Two of 12 reference replies already missed the floor and the median margin was just 7.62 ms. Both v179 replies missed, at 297.250 and 298.623 tok/s. They spent 21.32 and 13.87 ms more in target verification than the reference median, including 15.30 and 8.57 ms more at width eight.
* Seed 19 produced 284 tokens. All 12 reference replies passed. The first candidate fell to 289.503 tok/s, 34.20 ms beyond its budget. Width two alone took 67.77 ms longer than its historical median. The repeat reached 323.987 tok/s. Keep both starts. The per-width totals cannot identify an individual slow kernel or establish a cause.

Acceptance remained 1,624/1,944 proposals over 507 fixed rounds and 2,085/3,012 over 2,429 review rounds. That yields 4.191 and 1.857 visible intervals per round. The new code runs only during prefill. The slower generation requires independent investigation.

**Decision.** Keep four-stage signed Q8 opt-in. Fixed prefill improved twice, but only nine of 12 fixed replies cleared 300 tok/s and pooled throughput missed 316. The reverse review lost prefill and streaming speed. Retain v147 as development control, v57 qualified and v4-slim available. No release or qualification claim. Reserve near-capacity and unseen tasks for a candidate that passes the initial comparisons.
