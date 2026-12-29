# Overlapping selection with the query projection

[Reproduction](../benchmarks/README.md#v102-graph-overlap) · [Intervals](../benchmarks/v102-join.csv) · [Order comparisons](../benchmarks/v102-summary.csv) · [Nsight Systems](../benchmarks/v102-timeline.csv)

## v102 graph replay

The [v99 review](INDEX_REUSE.md#nsight-systems-audit) took 1.50 seconds selecting the sparse blocks after scoring. The selector reached about 77% of peak DRAM throughput late in the review, with 18% issue activity. The [Q8 query projection](../benchmarks/v90-compute.csv) spent about 81% of cycles issuing instructions with little DRAM use. Can the two share the GPU and complete sooner?

[The probe](../tests/join_query.cu) launches CUDA Graphs for the v89 two-key scorer, 512-thread selection and the 2,048 × 8,192 packed Q8 query. It times the interval through completion of both branches. It excludes packing, K and V, rotary encoding, downstream attention, initialization and graph capture. The graphs use separate input and output allocations.

The nine [scoring captures](../benchmarks/v98-samples.csv) cover layers 3, 19 and 39 at positions 38,400, 116,736 and 190,464. Each group uses one real query projection from layers 3, 7 and 15 at positions 38,400, 116,736 and 181,248 respectively. Only the earliest layer 3 pair comes from the same position and layer. These comparisons screen resource contention. The full engine must still validate dependencies and end-to-end gains.

For every arm and pairing, three graph replays independently matched all scores, causal padding, 131,072 selected IDs, 2,097,152 FP32 words and output fences. Compute Sanitizer reported zero errors. Two fresh processes reversed the sample order. Each timed observation averages 12 replays, with all arms evenly balanced over 24 passes. A cell compares medians within a process and sample.

| Schedule | Faster cells / 18 | Median change | Serial first / concurrent first | Early / middle / late |
| --- | ---: | ---: | ---: | ---: |
| Move selection to a second stream after scoring | 18 | −2.96% | −2.99% / −2.91% | −1.28% / −2.96% / −3.62% |
| Move scoring and selection to the second stream | 13 | −1.64% | −1.71% / −1.55% | +0.59% / −1.80% / −1.76% |
| Move the query to the second stream before scoring completes | 12 | −1.72% | −1.77% / −1.62% | +0.58% / −1.84% / −1.77% |

A separate Systems trace captured 36 intervals per arm. All three parallel schedules showed concurrency in every replay. The serial graph had up to 128 ns apparent intersection between adjacent nodes on a single stream. Raw timestamps are preserved and serial concurrency is counted as zero.

| Arm | Scoring ms | Selection ms | Query ms | Concurrent ms | First kernel to last kernel, summed ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial | 26.229 | 8.160 | 27.107 | 0 | 61.491 |
| Selection on second stream | 26.337 | 10.247 | 27.526 | 4.084 | 60.034 |
| Scoring and selection on second stream | 27.943 | 8.464 | 29.223 | 4.845 | 60.785 |
| Query on second stream | 27.852 | 8.455 | 29.220 | 4.848 | 60.679 |

**Advance only the first schedule to engine testing.** The other schedules overlapped more time and slowed both products enough to lose some of that saving. A 2.96% reduction in this small interval is not a request-level estimate. The engine already uses a side stream to fetch the next layer during a sweep. The selector needs independent synchronization to avoid waiting on the layer copy or replacing its completion event.
