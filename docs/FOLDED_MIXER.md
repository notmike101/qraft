# Folded Q8 products in the packed residual mixer

[Probe](../tests/fold_mixer.cu) · [Timing samples](../benchmarks/v113-mixer.csv) · [Paired summaries](../benchmarks/v113-summary.csv) · [Nsight Compute](../benchmarks/v113-compute.csv) · [Reproduction](../benchmarks/README.md#v113-folded-residual-mixer)

## Why test the mixer again?

The [v112 review trace](../benchmarks/v112-products.csv) contains 60,080 complete residual mixers across the three sweeps. The two Q8 products took 8.610 and 8.189 summed kernel seconds. [Normalization, activation and combination](../benchmarks/v112-shapes.csv) added 1.202, 0.200 and 1.706 s. The 19.907 s total includes the products counted in Q8. It is a sum of kernel durations, so its change must be checked against exclusive GPU time and request latency. The up projection and attention query share a grid. The [accounting script](../tools/mixer113.py) distinguishes them by input width.

[Earlier folding](FOLDED_Q8.md) shortened a Q8 reduction by moving a permutation to a separate pack kernel. [Packed normalization](PACKED_NORM.md) removed that pack operation. We tested whether the down projection could produce the permuted panel directly, then whether keeping all four branches together could eliminate the global gate array. Nothing in this experiment changes the model, data types or the engine defaults.

## Comparing the complete operation

Each row adds one change to the previous row. Time changes compare each arm with arm 0. Each batch size has four fresh processes with different input seeds and two sample orders per process. In each order we paired the median of ten timings per arm, each timing averaging eight full mixers. Two warm-up passes were excluded. The activations are synthetic, including zero and tiny branches. The four sets of real Q8 weights and norms cover the attention mixers at layers 0 and 26 and FFN mixers at 13 and 39. These are isolated CUDA event measurements.

| Arm | Operation | 256 positions, median (range) | 240 positions, median (range) |
| ---: | --- | ---: | ---: |
| 0 | v105 packed normalization and ordinary products | Reference | Reference |
| 1 | Permute the activated panel and use the three-stage folded up reduction | −2.12% (−2.39 to −1.98%) | −1.87% (−2.03 to −1.72%) |
| 2 | Produce both the activated panel and normal low record inside the down projection | −4.31% (−4.73 to −4.11%) | −4.15% (−4.32 to −3.79%) |
| 3 | Evaluate the gates and combine the four branches in one block | **−11.81%** (−11.91 to −11.73%) | **−10.69%** (−10.92 to −10.41%) |

Arm 3 won all 16 comparisons. At 256 positions the median reductions in time were 11.77% with the control first and 11.85% with the candidate first. Its incremental saving over arm 2 was 7.83%. Multiplying the 256-position median by 19.907 s suggests a **2.35 s** opportunity on review. This projection ignores different clocks, graph overhead, surrounding cache state and concurrency. No v113 request has been measured.

## Arithmetic and memory checks

The down warp owns four adjacent channels across eight tokens. It preserves the 260-value record and leaves the last four injection values unactivated. For the first 256 channels it also stores the activated value in the packed scratch panel at token index `token ^ ((column & 28) >> 2)`. The permutation stays within eight tokens and pairs with the first three XOR steps of the up reduction. The product still multiplies each FP32 input by the scale before multiplying by the code and accumulating. K lanes and addition order are unchanged.

In arm 3 the four warps of a block evaluate four corresponding columns of the four residual branches across 16 tokens. They publish sigmoid values to 1,024 bytes of shared memory. After a block barrier, 64 threads read them in the original branch order and compute the weighted sum. This removes the global gate write and subsequent read, each 8 MiB at 256 positions.

All five [control kernel fingerprints](../benchmarks/v113-instructions.csv) and the existing folded up kernel matched v112. The [shared harness](../tests/mixer_probe.cuh) checked buffer fences and bitwise equality for the normalized rows, all 260 values including the injection channels and the final outputs. This covers 2,688,000 FP32 words per 256-position mixer and 2,520,000 per 240-position mixer. Arms 1 and 2 also compared the full intermediate gate. Arm 3 checked that the entire unused gate buffer retained its sentinel. Compute Sanitizer memcheck reported zero errors for both the original and new probes.

### Nsight Compute at 256 positions

| Arm | Launches | Time μs | Warp instructions, millions | DRAM read MB | DRAM write MB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5 | 281.184 | 93.964 | 51.972 | 12.533 |
| 1 | 5 | 274.304 | 90.042 | 52.037 | 12.587 |
| 2 | 4 | 269.760 | 90.042 | 53.118 | 12.712 |
| 3 | 3 | 250.112 | 90.456 | 43.427 | 8.055 |

The combined up kernel used 128 registers per thread, the same as the control up projection. Its long-scoreboard stall fraction rose from 3.45% to 8.78%. The combined kernel took 111.136 μs against 111.328 μs for the original up kernel plus 26.720 μs to combine. All 17 launches recorded zero local load sectors. These counters are from a separate profiling process. Cache effects mean that the logical traffic avoided need not equal the measured DRAM change.

## Engine trial

Take arm 3 forward as a separate opt-in experiment against v105. Share the two kernel definitions with the probe. Restrict dispatch to the existing packed normalization path with 240 or 256 positions. Check that the eliminated gate output has no later consumers and that the panel and low records remain live through their consumers. Keep short shapes, generation, graph rollback, cache placement and scratch capacities unchanged. Leave general Q8 folding, Q6_K folding and the packed recurrent reader disabled.

Require the original five and the two new kernel fingerprints, bitwise probe results, Compute Sanitizer, Systems evidence for all normalizations and both products, and frozen route and draw hashes. Price the full combined operation once in the timeline. Compare independent fixed and review starts in both orders. Keep all timing and headroom observations, including failed trials. Reject a gain confined to isolated mixer measurements.
