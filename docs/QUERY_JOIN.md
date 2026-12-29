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

## v103 engine integration

[Native implementation](../src/engine.cuh) · [Compiled instruction fingerprints](../benchmarks/v103-instructions.csv) · [Joined intervals](../benchmarks/v103-joined.csv) · [Timeline](../benchmarks/v103-timeline.csv) · [Sweeps](../benchmarks/v103-sweeps.csv) · [Reproduction](../benchmarks/README.md#v103-parallel-prefill-selection)

The `spec150` switch `--prefill-select` enables a separate nonblocking stream for full 256-position prefill batches only. The main stream records an event after scoring. The second stream waits for that event, reads the scores and token positions, and writes the selected IDs. These have separate allocations from Q/K/V input and outputs. The main stream computes Q/K/V and rotary encoding, then waits for the selector before reading any ID. The independent events leave the next-layer transfer and its bank ownership unchanged. Graph capture includes both dependencies. Short batches and decoding keep their prior paths.

The comparison uses the v89 settings with two-key scoring. All 498 kernel instruction hashes matched v99. No extra device tensor storage is required. Timing still includes stream setup and graph work in the full process. A separate profiled four-turn review passed the sampled output, rendered byte, seed, stop, rollback and guarded memory checks. All [61,623,680 route bytes and 879,547 draw bytes](../benchmarks/v103-checks.csv) matched v89. This is a replay check of the frozen history.

For each complete 256-token attention step, start the interval at the index scorer and stop at the first downstream attention kernel. Each interval includes scoring, selection, packing, the query product, K and V products, rotary encoding and any stalls. The [checker](../tools/joint103.py) verifies the kernel set and reconciles totals against the original product and grid records. Count concurrent query and selector execution only for intersections of at least 1 μs to exclude timestamp noise.

| First token of sweep | Intervals | v89 joined s | v103 joined s | v103 concurrent |
| --- | ---: | ---: | ---: | ---: |
| 0 | 3,120 | 4.418 | 4.366 | 3,040 |
| 79,872 | 2,880 | 6.194 | 6.027 | 2,880 |
| 153,600 | 1,510 | 4.049 | 3.915 | 1,510 |
| All | 7,510 | 14.660 | 14.307 | 7,430 |

The selector took **more** summed time, 1.499 → 1.914 s. It overlapped the query for 0.761 s and its time with no other kernel active fell from 1.499 to 1.102 s. The query took 6.579 → 6.599 s. The complete joined interval fell by **0.353 s**. Across the three profiled sweeps the wall times were 157.045 and 156.720 s respectively. Host-to-device traffic remained 22.338 GB with 1.002 and 1.003 s outside kernel execution. These traces were captured on different occasions and include profiler overhead. Use the following unprofiled comparison for the performance decision.

### Paired requests

[Request rows](../benchmarks/v103-trials.csv) · [Fresh starts](../benchmarks/v103-attempts.csv) · [Anchors](../benchmarks/v103-anchors.csv) · [Hardware](../benchmarks/v103-hardware.csv) · [Prefill clocks](../benchmarks/v103-clock-summary.csv) · [Power](../benchmarks/v103-power.csv)

All eight standalone starts ran without profiling. The launcher hashed the model and dependencies before the series and captured CUDA modules from the live PID on each run. Each setting had two independent starts per workload. All 40 replies matched the reference inputs, generated IDs, rendered bytes, stop behavior and recorded task results. Counts of proposals, acceptances, rollbacks, expert requests and KV bytes agreed across each pair. No near-capacity or unseen workload is included.

| Case | Mean load s | Tokenize ms | Prefill s | Cold TTFT s | Warm TTFT ms | Process s | Pooled tok/s | Minimum tok/s | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed control | 9.014 | 24.08 | 121.342 | 122.653 | 10.52 | 142.493 | 317.166 | 297.269 | |
| Fixed parallel | 9.014 | 24.32 | 121.115 | 122.423 | 10.55 | 142.242 | 317.587 | 300.577 | |
| Review control | 7.407 | 104.54 | 159.954 | 161.372 | 1,662.01 | 202.027 | 193.510 | 182.453 | 149.775 |
| Review parallel | 7.452 | 97.94 | 159.361 | 160.782 | 1,662.74 | 201.463 | 193.577 | 182.393 | 149.834 |

Cold TTFT excludes load. Process time includes launch, load, tokenization, the full input and all replies. Follow-up speed includes the first-token waits. Generation and follow-up durations overlap. The worst warm review TTFT moved from 1,738.54 to 1,760.90 ms. Eleven of 12 fixed control replies reached 300 tok/s and all 12 parallel replies did. The selector change is disabled in decode. There is no reliable evidence of a generation gain.

| Order | Control / parallel prefill s | Saved prefill s | Saved TTFT s | Saved process s |
| --- | ---: | ---: | ---: | ---: |
| Review, parallel first | 160.034 / 158.373 | 1.661 | 1.655 | 2.004 |
| Fixed, control first | 121.326 / 121.184 | 0.142 | 0.145 | 0.232 |
| Fixed, parallel first | 121.358 / 121.047 | 0.311 | 0.315 | 0.272 |
| Review, control first | 159.873 / 160.349 | −0.476 | −0.476 | −0.876 |

The minimum reported free VRAM at reply boundaries was 741.71 MiB fixed and 871.71 MiB on review in both arms. The guard stayed at 640 MiB. Maximum sampled device use was 23,486 MiB. Minimum available host RAM exceeded 67 GiB. The link ran at Gen3 ×8. Mean prefill GPU utilization was at least 99.7% in every run. Software thermal slowdown appeared in 2,160 of 2,176 prefill samples. Median SM clocks were 1,350 or 1,365 MHz. Hardware protections were unchanged.

**Decision.** Keep the flag opt-in. Fixed prefill saved a mean 0.227 s and process time improved in both orders. The mean 0.593 s review saving did not repeat. The first pair saved much more than the diagnostic interval and the second regressed. Neither separate experiment establishes a combined gain with `--quad-index`. Keep v89 settings for development and v57 for qualification.
