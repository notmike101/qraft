# Paired Q6_K block scales in routed prefill

[Reproduction](../benchmarks/README.md#v206-and-v207-q6_k-paired-scales) · [CUDA implementation](../tests/six_pair.cuh) · [Source profile](../tools/six206.py) · [Timing analysis](../tools/six207.py)

## v206 identifying work in the 16-route kernel

The [two Systems traces](DOWN_ADDRESS.md#v194-where-the-time-goes) put 9.867 and 10.059 seconds of the review in the eight-chunk Q6_K down kernel alone, with negligible overlap. The [address-record test](DOWN_ADDRESS.md#v195-preparing-route-addresses) did not pay for a separate preparation pass. [Expanding popular experts](WEIGHT_AND_GRID.md#v174-bounded-q6_k-cache) added conversion, selection and memory costs. This experiment keeps the signed 6-bit codes, byte scales and FP16 block multipliers in the existing 6,720-byte layout. It requires no extra persistent or scratch storage.

Nsight Compute profiled the v195 control on layer 25 at position 130,816. The three 2,048-position windows had 948, 958 and 953 active pairs. Both the binary and the 1,704-instruction kernel fingerprint were checked. The kernel matches the v201 engine. The 1,024-cycle sampling interval produced no dropped bytes or buffer overflows. Dynamic instruction counts match the previous [v195 counters](../benchmarks/v195-compute.csv) exactly.

| Instruction group | Executed warp instructions | Samples when no instruction issued | Long-scoreboard samples with no issue |
| --- | ---: | ---: | ---: |
| Rounded input × block multiplier | 34.07% | 19.38% | 40.64% |
| FP32 fused multiply-add | 34.07% | 1.52% | 0% |
| Signed code extraction | 4.26% | 29.06% | 42.56% |
| Signed byte scale extraction | 3.73% | 8.86% | 4.25% |
| Integer product and FP32 conversion | 4.26% | 0.49% | 0% |
| Half conversion | 0.27% | 0.15% | 0% |
| Reduction | 8.25% | 9.78% | 0% |
| Loop addresses and control | 3.43% | 6.29% | 1.77% |
| Initial route lookup | 0.97% | 7.22% | 6.80% |

Selected [instruction groups](../benchmarks/v206-sites.csv) are pooled across the three launches. The complete table includes setup, loads and final scatter. The [four busiest consumers](../benchmarks/v206-hot.csv) are the same in all three windows. Signed shifts at `0x9e0` and `0xad0` account for 34,723 of 84,962 long-scoreboard samples with no issue. FMUL at `0x2610` and `0x4820` adds 29,145. These samples locate dependent instructions. A sample does not identify the exact producer or the number of recoverable cycles. See [all launch counters](../benchmarks/v206-compute.csv).

Each warp already forms each code × scale product once per lane and uses it for 16 positions. In one active warp, 64 such conversions feed 1,024 ordered FP32 products. Sharing the conversions within this tile cannot eliminate further duplicates. Instead, the two consecutive 256-feature blocks of an output row have adjacent half multipliers. They can share one aligned load and a common address calculation.

## v207 implementation and profiling

Each warp owns four of the 16 output rows in its block. Compute the plane pointers once using the block and warp indices, fetch each pair of block multipliers with one 32-bit load, then select the low or high half in order. Read each aligned pair of scale words with a single 64-bit read-only load. Keep `sixValue<2>`, the order of the rounded multiplications and accumulations, the XOR reduction, and the original scatter by rank. Arm 1 loops over the halves. Arm 2 unrolls both. Both use the same 128-thread grid and the same 8- and 4-route tails. This tests the changes together. It cannot isolate a speedup for any one of them.

The [instruction check](../benchmarks/v207-instructions.csv) matched all 19 recorded control symbols. The [separate Compute capture](../benchmarks/v207-compute.csv) compares the same three layer-25 windows with new seeded inputs. Time, instructions and DRAM reads are sums. Registers and issue activity are medians.

| Arm | Total ms | Instructions (billions) | Saved per active warp | Registers | Issue active | DRAM read MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 control | 10.596 | 4.400 | 0 | 166 | 75.33% | 735.80 |
| 1 loop | 10.323 | 4.312 | 60 | 167 | 75.58% | 733.85 |
| 2 unrolled | 10.268 | 4.182 | 149 | 163 | 73.70% | 735.53 |

Arm 2 executed 4.96% fewer instructions. All nine launches recorded zero local load and store sectors. Removing 149 instructions per active warp held across all three windows. Global load sectors fell by 1.07% while DRAM reads barely moved. The operands are already on the GPU. No PCIe or host-transfer improvement is implied.

## Complete routed intervals

The two independent processes use seeds 207 and 208. Each uses actual model weights with seeded activations and recorded router assignments. Six layers (16, 23, 24, 25, 32 and 39) each replay five real spans starting at 0, 67,584, 130,816, 172,032 and 186,368. Six additional skew and boundary patterns per layer run for correctness only. The control and each arm must agree bitwise on all 100,663,296 ranked FP32 outputs per strip. The harness verifies guard words and checks for at least 640 MiB free. Compute Sanitizer memcheck separately reported zero errors on layers 16 and 25.

After warmup the [strip harness](../tests/group_span.cu) measures three 6,144-position strips per event. Each strip includes all list construction, staging, gate and up projections, activation and down grids through scatter. Each of six arm permutations appears twice per span. The initial permutation changes with the seed. Compare the ratio of medians over 12 passes within each layer, span and seed. Splitting by which arm runs first leaves six observations per side. Keep all [raw measurements](../benchmarks/v207-strip.csv), including untimed checks with pass −1, and the [paired results](../benchmarks/v207-summary.csv). The harness uses CUDA events. It does not sample clocks for each event.

Across the [90 recorded windows](../benchmarks/v207-routes.csv) per seed, 86,141 pairs handled 1,371,354 assignments. The tails handled the other 103,206. The route check independently reconstructs pair counts from the hashed trace and confirms they match the active warp counts for the three profiled grids. All 132 correctness cases per arm passed across the two processes, including 72 boundary patterns. The timed data covers 2,160 events.

| Arm | Faster pooled cases | Median time change | Range | Seed 207 / 208 | Control first / candidate first |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 loop | 59/60 | −0.909% | −2.675% to +0.231% | −0.911% / −0.909% | −0.894% / −0.903% |
| 2 unrolled | 60/60 | −1.545% | −2.597% to −0.709% | −1.561% / −1.528% | −1.533% / −1.546% |

Splitting the unrolled results by relative order leaves **117 wins out of 120**. The control-first regressions on seed 207 were layer 25 (+0.152%) and layer 32 (+0.574%) at 130,816. The candidate-first regression on seed 208 was layer 24 at 172,032 (+0.739%). No case regressed in both orders. The loop arm regressed in five candidate-first comparisons, at worst +2.555%.

## Decision

Retain the unrolled arm for a combined experiment. The [trace weighting](../benchmarks/v207-weighted.csv) uses the complete interval from list construction to scatter in each matching [v194 window](../benchmarks/v194-down.csv). There were 744 eight-chunk Q4_K gate windows and 1,488 Q5_K gate windows feeding Q6_K down per review. Together these span 25.501 s on v147 and 25.938 s on v192. Multiply each gate family's total by its median strip change within one seed. Do not add the down time again. Leave the six-chunk remainder and all Q5_K down work unchanged.

The unrolled estimate is **0.373–0.406 seconds saved** over both traces and seeds. Using only one relative order at a time gives 0.372–0.405 s. The loop estimate is 0.217–0.235 s. The two traces cover the same workload. They do not provide independent evidence of a faster request. The historical [1.115 s sample deviation](GATE_INPUTS.md) is larger than the expected difference. Combine arm 2 with the earlier two-stage gate permutation, measure both together and check for regressions before an opt-in engine comparison.

This is a standalone replay. No change to CLI defaults, context, precision, sampling, cache policy or the 640 MiB guard. No new request, TTFT or generation speed is claimed. Keep v57 qualified and v147 as development control. No release.
