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

**Keep v142 opt-in and retain v131 for development.** All four pairs improved fresh prefill, time to first token and process duration. Mean process savings were 0.387 s fixed and 1.745 s review. Fixed pooled throughput cleared 316, but seed 17 in the first candidate process reached only 299.329 tok/s. Only 11 of 12 replies cleared 300. The prefill change leaves draft and verification costs essentially intact. The small streaming differences do not establish a generation gain. Both prefill and both agent goals remain open. No v57 qualification, unseen workload or transfer-task result is claimed. The [next experiment](OPTIMIZATION_ROADMAP.md#next-projection-experiment) tests the interaction with compact attention.
