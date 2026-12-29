# Sharing a 32-route expert input across warps

[Q8 measurements](PROJECTION_ISSUE.md) · [Paired strip comparisons](../benchmarks/v91-summary.csv) · [All observations](../benchmarks/v91-strip.csv) · [Reproduction](../benchmarks/README.md#v90-and-v91-projection-replay-and-shared-gate-inputs)

The [v89 profile](../benchmarks/v89-timeline.csv) put 23.07 exclusive seconds in grouped gate and panel operations. The [v86 counters](../benchmarks/v86-compute.csv) showed roughly 20% long scoreboard stalls in the main 32-route grid. Each warp reads the same input for different weights. Could sharing it across a block save time?

**Retain the direct v89 loads.** The best aggregate median reversed with execution order in both formats, independently in both processes. No candidate earned a full request trial. No new prefill or generation rate is claimed.

## Implementation

The [standalone test](../tests/stage_quads.cuh) copies strips of aligned float4 inputs from the packed activation panel to shared memory with CUDA asynchronous copies. A strip covers two or four groups of 32 input columns for 32 expert assignments. All warps in the block use it. Each thread retains the original FP32 product sequence, 128 accumulators and reduction trees. The block waits for its next strip and releases the previous storage before it can be overwritten. Empty final commits complete the pipeline without reading past the end.

The experiment changes only the main 32-route grid. The [existing product](../src/routed_tiles.cuh) accepts an optional staged reader through template deduction. Ordinary callers pass device pointers. All 25 previous six-chunk kernel [instruction hashes](../benchmarks/v91-instructions.csv) matched v89. Neither the route lists nor the 425,472 bytes of spare global scratch change. Shared memory is local to the kernel.

## Matched tests

Two processes use seeds 91 and 92, the frozen review routes at five positions, eight layers of real model weights and synthetic activations. Each 3,072-position strip covers two six-chunk windows. The strip includes clearing, grouping, staging, gate/up, activation, down, tails and scatter. Each CUDA event averages three strips. Compare medians of five forward and five reverse passes separately by seed, layer and starting position. A positive change means slower. The denominator is 80 paired comparisons per format per candidate.

| Arm | Threads | Steps × buffers | Shared per block | Q4_K median, wins | Q5_K median, wins |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 128 | Direct control | 0 | — | — |
| 1 | 128 | 2 × 2 | 16 KiB | +3.845%, 0 | +3.211%, 0 |
| 2 | 128 | 4 × 2 | 32 KiB | +3.832%, 0 | +1.988%, 8 |
| 3 | 256 | 4 × 2 | 32 KiB | −0.550%, 51 | −0.651%, 43 |
| 4 | 256 | 4 × 3 | 48 KiB | +0.176%, 32 | +0.282%, 33 |

Arm 3 was **0.606% slower on Q4_K and 1.402% slower on Q5_K** with the control first. With the control last, it was 1.961% and 2.208% faster respectively. The sign reversed for each seed separately. The five variants shared a forward/reverse ordering. The test cannot separate neighboring kernel effects from clock changes. Arm 3 also changes the thread count, so its difference from the control cannot be attributed entirely to staging.

The test checks all 50,331,648 FP32 words of each ranked output, reference finiteness and buffer fences. Six additional constructed routing distributions per layer and seed cover capacity and boundary cases and are excluded from timing. Compute Sanitizer memcheck and synccheck reported zero errors on both profiler cases. The [final rebuild](../benchmarks/v91-rebuild.csv) matched the instructions of all 497 v89 verifier kernels and all 33 six-chunk kernels in the probe.

## Nsight Compute

[240 launches](../benchmarks/v91-compute.csv) cover the control and four candidates on layers 2 and 25 at offset 130,816. The table compares the main grid only over two windows. Sector counts and time are sums. Stall columns average the two launches.

| Gate | Arm | Time ms | Global load sectors M | L2 read sectors M | DRAM read MB | Long scoreboard | Barrier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 0 | 4.952 | 1,289.80 | 267.52 | 442.81 | 19.88% | 0% |
| Q4_K | 3 | 4.991 | 181.47 | 181.03 | 453.44 | 8.74% | 7.76% |
| Q5_K | 0 | 5.064 | 1,284.74 | 295.49 | 515.57 | 21.59% | 0% |
| Q5_K | 3 | 5.214 | 187.58 | 184.80 | 537.70 | 6.61% | 6.68% |

Global load sectors fell by about 86% but DRAM reads increased. Much of the original traffic was served by cache. Staging added synchronization and raised executed warp instruction counts by 3.8% and 4.1%. Neither main path used local loads or stores. Arm 3 recorded zero shared-load bank conflicts. A new test should avoid block-wide waits or directly reduce product work. Preserve this probe as a control for such experiments.
