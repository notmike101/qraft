# CPU and GPU overlap for shared expert projections

[Host arithmetic](../tests/shared_cpu.cpp) · [GPU and host streams](../tests/shared_expert.cuh) · [Whole strips](../tests/group_span.cu) · [Audit](../tools/share122.py)

## What can run independently?

Each six-chunk window sends the same 1,536 input rows to the routed experts and the shared expert. The GPU can run the eight selected experts for every position while ten CPU workers compute the shared gate and up outputs for a suffix. The [v121 Systems trace](../benchmarks/v121-shapes.csv) priced the shared 2,048 × 512 gate and up grids at 3.232 summed seconds over 4,750 full windows. Replacing 192 of 1,536 positions at proportional cost would save about 404 ms before any overhead. This is the scale of this specific opportunity.

The probe keeps the v117 routed path and the GPU's original Q8 weights. The CPU expands signed codes and FP16 scales from the same checkpoint. The [AVX2 implementation](../tests/shared_cpu.cpp) works on three tokens at once. Each dot product keeps 32 FP32 accumulators with column order modulo 32, rounds input times scale, uses fused multiply-add with the signed code and reduces at distances 16, 8, 4, 2 and 1. The machine uses a Core i9-10900KF with 10 physical cores and 20 hardware threads. Only the companion C++ translation unit requests AVX2. CPU packing, thread creation and host allocation are setup outside the timed strips.

## Memory and launch contract

| Arm | CPU positions | GPU positions | Device to host per window | Host to device per window |
| --- | ---: | ---: | ---: | ---: |
| 0, original GPU | 0 | 1,536 | 0 | 0 |
| 1, relocated GPU | 0 | 1,536 | 0 | 0 |
| 2, small suffix | 96 | 1,440 | 768 KiB | 384 KiB |
| 3, large suffix | 192 | 1,344 | 1.5 MiB | 768 KiB |

The updated layout uses the final 6 MiB of the existing 102 MiB routed input allocation. The routing kernels finish reading that input before the side stream writes either result. Ranked down outputs use the first 96 MiB. The GPU and CPU each write their own disjoint positions. The shared input transpose can still use the previous activation area. No device allocation is added. The probe reserves 2.25 MiB of pinned host buffers and materializes one layer's CPU weights at a time.

A nonblocking stream copies the input suffix and invokes a host function that runs the worker pool. No worker calls CUDA. The stream waits for the routed gate before the return copies. The primary stream runs the rest of the routed path and the GPU's share of the shared projections. It waits for the return copies before the window closes. The large suffix would add 7.471 GB D2H and 3.736 GB H2D over the review's 4,750 full windows. These are requested bytes. They exclude the ordinary expert uploads, which the strip probe does not simulate.

## Validation and timing

Each process uses the eight layers and five frozen review offsets from the [three-tile gate probe](TRIPLE_GATE.md#measurements), first checking synthetic activations against actual model weights. Six constructed boundary cases per layer are checked separately. Each 3,072-position strip validates 50,331,648 routed rank values and 3,145,728 shared gate/up values bitwise. The graph build also clears the scratch loan and rechecks **each** window after replay. Each build matches the v121 executable on 39 kernel fingerprints. The triple-route option is disabled. Both builds passed Compute Sanitizer memcheck on layers 2 and 25.

A timed observation averages three strips, including both transfers, the callback, stream dependencies, all routed work, gate and up. The timing ends before the shared activation, shared down, final weighted combination and the rest of the layer. Each configuration has two independent processes. Compare ten alternating passes in two groups of five by order. The tables include all timed observations, with separate zero-time validation rows. Means and high percentiles include the slowest runs.

## Direct launches and graph replay

[Direct timings](../benchmarks/v122-strip.csv) · [Pairs](../benchmarks/v122-summary.csv) · [Instructions](../benchmarks/v122-instructions.csv) · [Graph timings](../benchmarks/v123-strip.csv) · [Pairs](../benchmarks/v123-summary.csv) · [Instructions](../benchmarks/v123-instructions.csv)

Each cell gives mean / p95 / p99 milliseconds across 400 timed observations. Compare arms within a process. The two builds differ in submission and default stream mode.

| Launch and seed | GPU original | GPU relocated | CPU 96 | CPU 192 |
| --- | ---: | ---: | ---: | ---: |
| Direct 122 | 18.427 / 20.33 / 23.19 | 18.427 / 20.22 / 23.01 | 18.487 / 20.27 / 23.34 | 18.515 / 21.56 / 26.43 |
| Direct 123 | 18.907 / 21.76 / 27.89 | 18.931 / 22.30 / 25.84 | 18.715 / 21.31 / 23.85 | 18.492 / 20.80 / 24.13 |
| Graph 123 | 18.196 / 19.71 / 22.83 | 18.130 / 19.70 / 22.93 | 18.298 / 19.77 / 20.52 | 18.268 / 19.64 / 20.79 |
| Graph 124 | 18.185 / 19.72 / 20.52 | 18.259 / 19.96 / 22.35 | 18.592 / 20.22 / 23.21 | 18.670 / 20.24 / 26.60 |

With direct launches, the 96- and 192-position splits beat the original GPU in 139 and 137 of 160 matched comparisons. The larger split changed median time by −0.818%, −0.853%, −0.875% and −0.907% across the two orders of each seed. Outliers reversed the first process mean. With one captured graph per window the same splits won only 11 and 13 comparisons. For 192 positions the four medians became +1.058%, +0.947%, +1.562% and +1.385%.

## Where the time went

Nsight Systems captured layers 2 and 25 at offset 130,816. Each row sums four windows. Overlap uses the union of GPU kernel intervals. The tail runs from the final kernel to completion of the last return copy when it ends later. It can include time before the copy begins.

| Submission and suffix | Host ms | Host over kernels ms | All copies ms | Copies outside kernels ms | Tail ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Direct](../benchmarks/v122-overlap.csv) 96 | 9.9388 | 9.9337 | 0.8173 | 0.0000 | 0 |
| Direct 192 | 19.6374 | 19.6011 | 1.5612 | 0.0103 | 0 |
| [Graph](../benchmarks/v123-overlap.csv) 96 | 9.0323 | 9.0323 | 0.7405 | 0.3665 | 0.4159 |
| Graph 192 | 22.4272 | 22.4272 | 1.4608 | 0.6674 | 0.6483 |

In all eight graph windows with CPU work, the callback finished 0.634–5.798 ms before the final GPU kernel ended. The first return copy began 34.43–40.03 µs **after** that kernel ended. This exposed about 102–105 µs per window for 96 positions and 160–164 µs for 192. These traces describe the observed schedule on this machine. They do not establish a CUDA ordering guarantee.

**Decision.** Keep both builds test-only. Direct launch medians justified testing graph replay. Replay lost in both orders on both seeds before adding normal expert uploads or counting setup. More CPU workers alone would leave the observed delay in place. Reopen only with a way to submit the return earlier and demonstrate overlap under replay, then require repeatable whole-strip gains before spending full requests. See the [reproduction guide](../benchmarks/README.md#v122-and-v123-shared-expert-overlap).
