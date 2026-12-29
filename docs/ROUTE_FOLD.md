# Reducing routed expert outputs

[Reproduction](../benchmarks/README.md#v109-routed-down-reduction) · [Activation layout](COMPACT_DOWN.md) · [Wider gate](QUAD_ROUTES.md) · [Reference scatter](../src/scatter.cuh)

## Where the time goes

The [v105 review profile](../benchmarks/v108-timeline.csv) attributed 42.67 s of exclusive kernel time to grouped and single expert stages. The [v92 breakdown of v89](../benchmarks/v92-exposure.csv) measured 9.70 s for the 16-route Q6_K down grid and 4.28 s for Q5_K. A 3% reduction in those two grids would save about 0.42 s before other effects. The [v108 comparison](LANE_DELTA.md#paired-requests) showed that a gain this small can disappear over a full request. Measure the entire routed operation before pursuing integration.

## v109 swapping activation loads

[Implementation](../src/grouped.cuh) · [Standalone launch](../tests/compact_down.cuh) · [Ordered tree checks](../tools/fold_routes.py)

Each warp produces four output channels for up to 16 expert assignments. Every lane accumulates its share of all 64 dot products. The warp then performs two sets of 32 reductions. The first stage exchanges a value with the lane 16 places away. The original code selects a send register and a local register based on which half of the warp is executing.

The experiment exchanges the two four-route activation groups within each eight-route tile for lanes 16–31. Every lane can now send its upper register and keep the lower one. The original activation layout, weights, multiply sequence, assignment lists, output placement and residual grids stay fixed. The first XOR step orders the operands by lane. The four subsequent steps use the ordinary reduction. The [host test](../tools/fold_routes.py) compares ordered trees of (route, output channel, K lane) for occupancies 13 through 16. These include partly filled tiles. The CUDA check compares every ranked FP32 output bitwise.

### Method

The [strip harness](../tests/group_span.cu) uses actual Qwen4 model weights from layers 2, 7, 16, 23, 24, 25, 32 and 39. It uses the frozen 192,574-token review's expert assignments at positions 0, 68,864, 130,816, 174,336 and 189,184. Input activations are deterministic synthetic FP32 values. Each strip processes two consecutive windows of 1,536 positions. All arms include zeroing, routing lists, input staging, gate/up, activation, down, residual grids and scattering. One CUDA event observation averages three complete strips after a warm-up. This interval excludes input synthesis, checkpoint loading and output checks.

Two processes use different seeds. Each has ten measured passes per real case, five in each relative order. A comparison uses medians within a seed, layer, position and order. Negative percentages mean less time. Six additional constructed distributions per layer and seed exercise skew and list limits outside the timing sample. Each of the 176 comparisons for correctness checks 50,331,648 FP32 words and both output and workspace fences, with 425,472 bytes left over in the existing workspace. The timing sample contains 1,600 observations. Two independent sanitizer probes use layers 2 and 25 at position 130,816. Separate Nsight Compute reports cover every kernel in both arms for those two cases.

### v109 evidence

[All observations](../benchmarks/v109-strip.csv) · [Order comparisons](../benchmarks/v109-summary.csv) · [Compute counters](../benchmarks/v109-compute.csv) · [GPU instruction hashes](../benchmarks/v109-instructions.csv)

All output and fence checks passed. Compute Sanitizer reported zero errors. All 25 shared six-chunk kernels matched the v105 instruction fingerprints. Two new kernels implement the changed load and first reduction stage.

| Gate / down | Faster comparisons | Median change | Control first | Candidate first | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K / Q5_K | 0/40 | +2.211% | +2.245% | +2.188% | +2.011 to +2.837% |
| Q4_K / Q6_K | 40/40 | −0.283% | −0.262% | −0.298% | −0.415 to −0.111% |
| Q5_K / Q6_K | 71/80 | −0.215% | −0.204% | −0.296% | −0.719 to +0.363% |

| Main down grid, two windows | Q5_K control | Q5_K swapped | Q6_K control | Q6_K swapped |
| --- | ---: | ---: | ---: | ---: |
| Compute duration, ms | 4.102 | 4.423 | 5.232 | 5.256 |
| Warp instructions, millions | 1,538.86 | 1,527.50 | 2,167.12 | 2,131.82 |
| Registers | 168 | 168 | 166 | 168 |
| Local load sectors | 0 | 22,953,984 | 0 | 0 |
| Local store sectors | 0 | 17,215,488 | 0 | 0 |
| Mean issue activity | 68.08% | 62.95% | 75.12% | 73.37% |

**Decision.** Reject the Q5_K load swap. It lowered instruction count but introduced local memory traffic and lost every comparison. Preserve the Q6_K result for comparison. It saved a median 0.255% on the full strip and won 111/120 comparisons across the two gate types. Its two profiled down kernels alone ran slightly longer. The profile and event measurements have different scopes and workloads. No fresh-request savings are claimed. Test moving the permutation into gate output stores to recover ordinary down loads while simplifying more of the reduction. Leave v105 unchanged.
