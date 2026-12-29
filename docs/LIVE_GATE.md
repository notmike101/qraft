# Shorter input lifetimes and warp-shared scales

[Gate variants](../tests/live_gate.cuh) · [Inner loop](../src/routed_tiles.cuh) · [Strip harness](../tests/group_span.cu) · [Audit](../tools/live124.py)

The [v118 screen](OPTIMIZATION_ROADMAP.md#v118-three-tile-gate-screen) put 15.172 summed seconds of review prefill in the grouped 32-route gate alone. Each thread maintains 128 FP32 sums. The [v120 control](../benchmarks/v120-compute.csv) used 255 registers per thread, leaving two resident blocks per SM. Test whether consuming inputs sooner or sharing coefficient calculations reduces the cost of the main gate.

## What the compiler scheduled

Disassemble the Q4_K and Q5_K specializations of the v121 control. In a single 256-column iteration the warp issues 64 vector loads for the input across eight steps. Before the first input updates an accumulator, Q4_K loads 16 vectors and Q5_K loads eight. Further loads overlap their use. Count every component as live from its load until its fourth and final multiply-add. This counts issued instructions in program order, without estimating latency or the time of load completion. The audit checks all 256 component offsets per iteration and the four uses of each.

| Build and format | Loop instructions | Peak live inputs | Mean live | Mean instructions until first use |
| --- | ---: | ---: | ---: | ---: |
| Control Q4_K | 1,458 | 93 | 55.80 | 304.95 |
| v124 Q4_K | 1,459 | 96 | 57.38 | 309.70 |
| v125 Q4_K | 1,340 | 93 | 57.47 | 289.18 |
| Control Q5_K | 1,506 | 90 | 51.94 | 283.76 |
| v124 Q5_K | 1,507 | 93 | 50.96 | 270.43 |
| v125 Q5_K | 1,386 | 87 | 56.93 | 299.45 |

**v124** consumes one vector of four positions at a time in the source. Each vector updates all four rows before the next vector is read. The compiler still read ahead across iterations. Both variants used 255 registers. The increased peak and unchanged occupancy rule out the intended register benefit.

**v125** returns to the original activation loads and distributes the four rows of scale work across the warp. Lanes 0–15 decode the gate rows and lanes 16–31 the up rows. The group of eight lanes for each row prepares its eight scale and minimum pairs. Each step broadcasts them using shuffles. Unlike [earlier separate gate and up tests](PAIRED_LOADS.md), this joint kernel reuses one decoded value over 32 routed positions. FP16 block scales multiplied by up to six scale bits and five code bits fit in FP32. The subtraction retains a single rounding. The accumulation and XOR reduction order stay fixed.

## Whole strips and counters

Each build matches all 37 common v121 kernel fingerprints. Both use 128 threads and a launch bound of two blocks per SM. A third would require a much smaller register footprint. The earlier [spill experiment](TRIPLE_GATE.md#the-register-limit-changed-the-result) showed the cost of forcing that bound. Each probe covers the same two 1,536-position windows, eight layers, five actual route offsets, six boundary distributions, real weights and synthetic inputs as the [shared projection study](SHARED_CPU.md#validation-and-timing), here timing only the routed path. Each comparison uses all 50,331,648 ranked results, including down and scatter. Each seed runs ten alternating passes per timed shape. Compare medians of five passes for each order separately.

- v124 [instructions](../benchmarks/v124-instructions.csv), [lifetimes](../benchmarks/v124-lifetimes.csv), [raw times](../benchmarks/v124-strip.csv), [pairs](../benchmarks/v124-summary.csv) and [Nsight Compute](../benchmarks/v124-compute.csv)
- v125 [instructions](../benchmarks/v125-instructions.csv), [lifetimes](../benchmarks/v125-lifetimes.csv), [raw times](../benchmarks/v125-strip.csv), [pairs](../benchmarks/v125-summary.csv) and [Nsight Compute](../benchmarks/v125-compute.csv)

Both probes passed all 176 strip checks per build, including the constructed boundaries. Compute Sanitizer reported zero errors for both builds on layers 2 and 25. All timings below include outliers. Negative changes indicate faster execution.

| Test and seed | Control mean / p95 / p99 ms | Candidate mean / p95 / p99 ms | Median change control first / candidate first | Wins |
| --- | ---: | ---: | ---: | ---: |
| v124 / 124 | 16.499 / 18.25 / 21.93 | 16.645 / 18.41 / 21.40 | +1.352% / +0.444% | 12/80 |
| v124 / 125 | 16.227 / 17.96 / 21.26 | 16.309 / 18.02 / 21.36 | +1.241% / +0.287% | 14/80 |
| v125 / 125 | 16.293 / 18.27 / 20.95 | 16.453 / 18.34 / 20.73 | +1.983% / +0.921% | 15/80 |
| v125 / 126 | 16.300 / 18.82 / 22.11 | 16.590 / 19.00 / 25.07 | +2.009% / +1.123% | 16/80 |

Nsight Compute replayed two windows on layer 2 for Q4_K and layer 25 for Q5_K at offset 130,816. The time column sums the two main gates in each arm. Percentages are means across the two grids. All sampled main grids had zero local load and store sectors.

| Test and gate | Registers | Issue active | Long scoreboard stalls | Main gate ms |
| --- | ---: | ---: | ---: | ---: |
| v124 Q4_K | 255 → 255 | 66.29 → 66.02% | 20.75 → 20.73% | 5.216 → 5.225 |
| v124 Q5_K | 255 → 255 | 66.64 → 63.36% | 22.99 → 26.72% | 5.291 → 5.544 |
| v125 Q4_K | 255 → 254 | 66.40 → 59.58% | 20.71 → 23.08% | 5.210 → 5.366 |
| v125 Q5_K | 255 → 249 | 66.56 → 57.22% | 22.89 → 25.96% | 5.298 → 5.696 |

**Decision.** Reject both for integration. The first probe increased peak live inputs in both formats. The second removed about 8% of loop instructions, but issue activity fell and achieved occupancy remained close to 16.5%. Both lost in both orders on both seeds. No full-request speedup is claimed. The experiments leave control weights, arithmetic, routes and production dispatch intact.

## v138 resident warps

[CUDA query](../tests/gate_residency.cu) · [Resource data](../benchmarks/v138-gate.csv) · [Reproduction](../benchmarks/README.md#v138-gate-occupancy)

The [v137 review](../benchmarks/v137-shapes.csv) spent 15.345 summed seconds on 4,750 launches of the 32-route grid. The [attention split](COMPACT_ATTENTION.md#v134-register-pressure) recovered performance by controlling its register budget. Can the expert gate keep its 128 accumulators and add just one or two resident warps without spilling? Keep four rows and 32 assignments per warp. Reduce threads per block and increase the grid width proportionally. Query the resulting kernels with the CUDA occupancy API on the RTX 3090. Both 128-thread reference kernels match the production v137 instruction hashes.

| Threads | Minimum blocks requested | Resident warps allowed | Registers per thread | Local bytes per thread Q4_K / Q5_K |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 8 | 255 | 0 / 0 |
| 128 | 3 | 12 | 168 | 368 / 400 |
| 64 | 4 | 8 | 255 | 0 / 0 |
| 64 | 5 | 12 | 168 | 368 / 400 |
| 32 | 8 | 8 | 255 | 0 / 0 |
| 32 | 9 | 12 | 168 | 368 / 400 |

All three stricter bounds produced 269 local load and 246 local store instructions in Q4_K and 237 loads and 221 stores in Q5_K. The loose bounds had none. These are static SASS counts. The API gives maximum resident warps for each compiled kernel. Neither measure gives achieved occupancy, memory traffic or latency. Reject the hypothesis of a spill-free intermediate configuration for these six shapes on this build. Retain the existing grid. A further test must change the number of live values.
