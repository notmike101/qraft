# Separating block size, staging and prefetch on the 32-route gate

[Raw timings](../benchmarks/v92-strip.csv) · [All passes](../benchmarks/v92-balanced.csv) · [By order](../benchmarks/v92-summary.csv) · [Nsight Compute](../benchmarks/v92-compute.csv) · [Reproduction](../benchmarks/README.md#v92-balanced-gate-comparison)

## How much of the request can change?

The [v91 experiment](SHARED_GATE.md) combined a larger thread block with staged reads. Timing depended on which arm ran first. To isolate both effects, v92 changes only the main 32-route gate grid and measures the surrounding work too.

The [new breakdown](../benchmarks/v92-exposure.csv) uses the existing v89 Nsight Systems database for the 192,574-token opening. It separates Q8 shapes by input width and launch grid and identifies the gate and down specializations by weight format and number of routes. Recombining the rows reproduces every v89 family count, duration and overlap field in each sweep. The sweeps cover 751 chunks of 256 positions. Request timing includes another 318 tokens outside those ranges.

| Operation | Summed kernel s | Only kernel active, s | Also free of copies and clears, s |
| --- | ---: | ---: | ---: |
| Q8 GDN input, 2,048 × 12,288 | 29.441 | 29.437 | 28.823 |
| Q8 output, 4,096 × 2,048 | 13.074 | 13.070 | 12.837 |
| Q8 query, 2,048 × 8,192 | 6.579 | 6.579 | 6.513 |
| Main Q4_K gate | 8.747 | 8.747 | 8.519 |
| Main Q5_K gate | 6.403 | 6.403 | 6.403 |
| 16-route Q6_K down | 9.700 | 9.700 | 9.700 |
| 16-route Q5_K down | 4.279 | 4.279 | 4.148 |
| Sparse attention tiles | 12.567 | 12.566 | 12.448 |
| Index scoring | 5.184 | 5.184 | 5.123 |
| Sparse selection | 1.499 | 1.499 | 1.480 |

The tested gate accounts for **15.15 s** of the 23.07 s grouped gate family. A 5% reduction in those grids would be worth about 0.76 s before downstream effects. The three large Q8 products account for **49.09 s** as the only active kernel. Closing the entire 25.16 s review gap there alone would need about a 51% cut. These estimates use profiled work to size opportunities. Only independent requests can establish savings.

## Experiment

| Arm | Threads | Main activation read | Hypothesis |
| ---: | ---: | --- | --- |
| 0 | 128 | Direct, v89 | Control |
| 1 | 256 | Direct | Twice as many warps can use the same cached panel without barriers |
| 2 | 256 | Two shared buffers, four steps per buffer | Sharing reads offsets the wait and extra instructions in v91 arm 3 |
| 3 | 256 | Direct plus L1 prefetch | Hinting four steps ahead hides dependency stalls without a block barrier |

All arms use the same GGUF weights, input values within a comparison, frozen expert routes, remaining gate grids, compact down projections and ranked scatter. Arm 3 assigns a different four-route vector to each warp and bounds every hint to the panel. The [probe](../tests/balanced_gate.cuh) is excluded from the default build.

Two fresh processes use seeds 92 and 93. Timed inputs pair deterministic synthetic activations with five real route spans at each of eight layers. A strip contains two 1,536-position windows. Before timing, compare all 50,331,648 FP32 words against the control and check the scratch and output fences. Six additional boundary patterns per layer and process test dispatch and storage only. No GPU event covers the correctness copies.

Each timed case starts with a warm-up. The four pass orders are `0132`, `1203`, `2310` and `3021`. Each arm occupies each slot once and follows each other arm once within the four passes. The starting row and direction depend on the seed. Repeat the square three times. Dependencies across pass boundaries are uncontrolled. Each of the 3,840 reported event intervals measures three complete strips, including clears and list building. NVML clocks bracket each event interval. Endpoint samples cannot reconstruct clocks during a strip.

For each seed, layer and start, divide the candidate median over 12 observations by the control median and subtract one. Each format has 40 such comparisons per pair. Also split the same observations according to which arm ran first within each pass, with six observations per arm per order. These splits diagnose order sensitivity. They are not independent replicates.

## Complete strip timings

Positive changes mean slower strips. The two order columns show the median percentage change when the control launches before the candidate and vice versa.

| Gate | Arm versus 0 | Wins / 40 | Min / median / max, % | Control first, % | Candidate first, % | Seed 92 / 93, % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 1 | 7 | −1.814 / +0.833 / +2.420 | +1.653 | −0.477 | +0.402 / +0.987 |
| Q4_K | 2 | 19 | −3.684 / +0.149 / +2.619 | +0.711 | −0.352 | −0.437 / +0.685 |
| Q4_K | 3 | 0 | +5.663 / +8.995 / +10.909 | +9.325 | +8.327 | +8.891 / +9.095 |
| Q5_K | 1 | 19 | −2.353 / +0.099 / +2.555 | +1.096 | −1.022 | −0.510 / +0.955 |
| Q5_K | 2 | 13 | −2.531 / +0.620 / +4.076 | +1.595 | +0.041 | −0.468 / +1.316 |
| Q5_K | 3 | 0 | +3.512 / +5.484 / +8.265 | +6.586 | +5.045 | +5.390 / +6.019 |

At **equal block size**, staged Q4_K beat direct 256-thread reads in 35 of 40 comparisons (median −0.405%). Both orders and both seeds agree on the sign. The same change for Q5_K won 13 of 40 (median +0.624%). The small Q4_K advantage disappears against the 128-thread control. Endpoint medians were 1,575 MHz for every Q4_K arm and 1,545 MHz for every Q5_K arm. Observations ranged from 1,350 to 1,995 MHz overall. No samples were discarded or adjusted for clock rate.

## Nsight Compute and decision

Each entry averages the main grid across two windows from one profiled strip per format at token 130,816. The two windows use the same layer. These are profiler observations, separate from the strip timings.

| Gate | Arm | L2 read sectors M | DRAM read MB | Warp instructions M | Long scoreboard % | Barrier % | Issue active % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 0 | 133.89 | 225.51 | 953.40 | 19.80 | 0 | 66.71 |
| Q4_K | 1 | 90.66 | 222.55 | 953.40 | 13.81 | 0 | 66.16 |
| Q4_K | 2 | 90.52 | 226.54 | 989.82 | 8.78 | 7.75 | 68.48 |
| Q4_K | 3 | 90.97 | 232.72 | 990.36 | 17.41 | 0 | 56.46 |
| Q5_K | 0 | 146.16 | 254.04 | 973.41 | 21.37 | 0 | 67.73 |
| Q5_K | 1 | 92.81 | 275.00 | 973.41 | 15.44 | 0 | 66.74 |
| Q5_K | 2 | 91.93 | 253.93 | 1,013.67 | 6.68 | 6.68 | 66.63 |
| Q5_K | 3 | 92.64 | 269.59 | 1,012.98 | 18.38 | 0 | 59.49 |

Larger blocks reduced L2 read sectors even without staging. Staging cut dependency stalls further but introduced synchronization. Prefetch added instructions and reduced issue activity. The [compiled control fingerprints](../benchmarks/v92-instructions.csv) match all 25 v89 six-chunk kernels and both v91 staged variants. The hinted kernels contain `CCTL.E.PF1` and the plain 256-thread kernels do not. No main grid recorded local load or store sectors.

All candidate outputs matched for all 176 timed and boundary cases. Compute Sanitizer memcheck reported zero errors on the two separate single-span checks. **Keep the 128-thread direct gate.** All three alternatives lost on the pooled case medians for each format. None advanced to a fresh-request comparison. The [v89 paired requests](PACKED_NORM.md) remain the development measurements and v57 remains qualified. See the [next experiments](OPTIMIZATION_ROADMAP.md#next-projection-experiment).
