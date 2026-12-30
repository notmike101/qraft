# Packing the recurrent query and key rows

[Reproduction](../benchmarks/README.md#v106-and-v107-recurrent-inputs) · [Control](PARALLEL_TAPS.md#v105-integration) · [CUDA code](../src/lane_delta.cuh) · [Complete step harness](../tests/recurrent_step.cu)

In the [v105 review](../benchmarks/v105-joined.csv), 22,530 recurrent steps took 7.257 seconds from the history snapshot to the end of the output gate. The state update itself took 6.108 summed seconds. A 16-lane group reads 128 query and 128 key values per position. Each lane reads eight components of each vector. The v105 projection is immutable during this step, which lets the preparation kernel choose the temporary layout without changing the model weights or recurrent state.

The reader must preserve two independent FP32 accumulators per lane. For lane `l`, term `j` and accumulator `p`, the original component is `32*j + 16*p + l`. The [layout test](../tools/lane106.py) checks the mapping and the independent inverse for every component. The packed reader fetches groups of two or four adjacent floats per lane. It keeps the original multiplication order, XOR reduction, sequential token dependencies and state coordinates. The head-major variant also packs the value rows into their own region. No layout persists outside this step.

## Replay protocol

Both experiments use the [three private projection samples and model weights](PARALLEL_TAPS.md#inputs-and-checks) with deterministic synthetic initial history and state. Each compares 4,759,552 words per step over two successive chunks. Checks cover the unchanged raw projection, all prepared rows after inverse layout, beta, decay, convolution history, recurrent state, output gating and scratch fences. The control in each four-arm group is the v105 configuration. Timings cover the history snapshot, producer, reader and gate in one CUDA Graph, averaged over eight steps. Both groups have 24 balanced passes per sample and process. Each process uses the opposite sample order. A cell compares medians within one sample and process.

## v106 layout screen

[All observations](../benchmarks/v106-step.csv) · [Order comparisons](../benchmarks/v106-summary.csv) · [Compute counters](../benchmarks/v106-compute.csv) · [Instruction hashes](../benchmarks/v106-instructions.csv)

| Arm | Vector width | Producer | Unroll | Faster cells / 6 | Median time change | Control first / test first |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 2 | Direct | 4 | 0 | +3.12% | +3.41% / +3.18% |
| 2 | 4 | Direct | 4 | 3 | −0.10% | +0.40% / −0.15% |
| 3 | 4 | Shared transpose | 4 | 3 | +0.04% | +0.50% / +0.12% |
| 5 | 4 | Head-major, shared transpose | 4 | 3 | −0.07% | +0.09% / −0.15% |
| 6 | 4 | Shared transpose | 2 | 0 | +2.29% | +2.47% / +2.37% |
| 7 | 4 | Shared transpose | 8 | 6 | −7.76% | −7.31% / −7.66% |

Direct four-wide stores raised median producer store sectors from 267,264 to 398,336. The shared transpose restored the original sector count at the expense of shared bank conflicts. At unroll four the reader fell from 35.59 to 31.40 million warp instructions. Global load sectors stayed at 9,502,720. Long scoreboard stalls increased from 47.16% to 63.32% for the shared variant. Complete step timings changed sign between processes on all three four-wide layouts at that unroll.

**Decision.** Arm 7 saved a median 20.22 μs per step. Test whether the improvement depends on packing, loop unrolling or their combination before changing the engine.

## v107 isolate loop unrolling

[All observations](../benchmarks/v107-step.csv) · [Order comparisons](../benchmarks/v107-summary.csv) · [Compute counters](../benchmarks/v107-compute.csv) · [Instruction hashes](../benchmarks/v107-instructions.csv)

| Arm | Q/K producer | Unroll | Faster cells / 6 | Median time change | Control first / test first |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Original | 8 | 0 | +14.51% | +14.53% / +14.34% |
| 2 | Original | 16 | 0 | +14.95% | +14.87% / +14.60% |
| 3 | Four-wide, shared transpose | 8 | 6 | −6.76% | −6.73% / −6.79% |
| 5 | Four-wide, direct | 8 | 6 | −7.00% | −7.09% / −7.13% |
| 6 | Four-wide, shared transpose | 16 | 6 | −6.83% | −6.88% / −6.80% |
| 7 | Four-wide, shared transpose | 32 | 6 | −4.46% | −4.24% / −4.68% |

The benefit required both changes. Nsight Compute measured 222.34 μs for the original reader, 254.43 μs for the same layout unrolled eight times and 197.41 μs for the packed reader unrolled eight times. Respective register counts were 56, 48 and 63, with 35.59, 36.18 and 30.68 million warp instructions. All three issued 9,502,720 global load sectors. The packed unroll-32 reader issued even fewer instructions but lost time relative to unroll eight. Both sanitizer runs reported zero errors.

**Decision.** Test arm 5 in the engine. It avoided a shared transpose and saved about 17 μs per complete step across the six cells. Multiplying the 17.57 μs median by the 22,530 steps in the review predicts roughly 0.40 s. That estimate is small enough to be masked by clock and process variation. Check the joined interval under Systems and both request orders without profiling.

## v108 integration

[Engine dispatch](../src/engine.cuh) · [Verifier switch](../tests/spec150.cu) · [Benchmark steps](../benchmarks/README.md#v108-packed-recurrent-inputs)

`--lane-delta` requires the v105 `--prompt-taps` and `--group-delta` settings. Only full 256-token prefill batches without an active journal enter the packed producer and reader. The pair uses the same scratch, snapshot, FP32 operations, state layout and gate projection as v105. Every layer can return immediately to ordinary execution for short batches, decoding or speculative verification. Leave the flag off to retain v105 dispatch.

### Nsight Systems audit

[Instruction fingerprints](../benchmarks/v108-instructions.csv) · [Route and draw hashes](../benchmarks/v108-checks.csv) · [Review checks](../benchmarks/v108-audit.csv) · [Per-step intervals](../benchmarks/v108-joined.csv) · [GPU timeline](../benchmarks/v108-timeline.csv)

The v108 binary reproduced all 498 v105 GPU instruction fingerprints and both new v107 kernels. The 61,623,680 route bytes and 879,547 sampling-draw bytes matched v105 byte for byte. All four turns matched the target IDs, rendered output, stops, proposals, accepted tokens and rollback counts. Both traces cover 22,530 complete recurrent steps in three layer sweeps. The final 318 tokens enter the request timer outside those sweeps.

| Recurrent stage | v105 s | v108 s |
| --- | ---: | ---: |
| History snapshot | 0.038 | 0.038 |
| Preparation | 0.708 | 0.717 |
| State update | 6.108 | 5.053 |
| Output gate | 0.394 | 0.397 |
| First stage through last stage | 7.257 | 6.214 |

The complete step saved **1.044 s** in the trace. Early, middle and late [reader medians](../benchmarks/v108-periods.csv) were 223, 225 and 225 μs against [259, 274 and 274 μs](../benchmarks/v105-periods.csv). The standalone replay understated the difference in this trace.

[Time by sweep](../tools/sweep108.py) explains why the profile alone does not establish a user-visible gain. Each second in a sweep counts once. A family receives time when only its kernels were active, including any overlap with copies. Other time includes concurrent kernels, gaps and kernels outside the named families. The step column covers only preparation, update and gating. The joined interval above includes the snapshot and intervening gaps and overlaps this table.

| Profile | Recurrent kernels s | Q8 s | Routed s | Sparse attention incl. index and selection s | Other s | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v105 | 7.204 | 71.248 | 42.668 | 19.247 | 14.498 | 154.867 |
| v108 | 6.161 | 71.871 | 42.987 | 19.380 | 14.514 | 154.913 |

The first sweep took 0.323 s longer even with 0.412 s saved in the joined interval. The other sweeps saved 0.122 and 0.155 s overall. In aggregate, Q8 and routed work took 0.941 s longer. These are independent profiles, so unrelated timing differences cannot be attributed to the flag. Both profiles copied 22.338 GB from the host and 185.266 GB locally. The [time outside kernels for host transfers](../benchmarks/v108-sweeps.csv) was 1.007 s in v108. Even perfect overlap of that portion would leave most of the prefill gap.

### Paired requests

[All 40 replies](../benchmarks/v108-trials.csv) · [Process starts](../benchmarks/v108-attempts.csv) · [Run settings](../benchmarks/v108-settings.csv) · [TTFT](../benchmarks/v108-waits.csv) · [Per-round statistics](../benchmarks/v108-rounds.csv) · [Reproduction](../benchmarks/README.md#v108-packed-recurrent-inputs)

Eight independent processes ran without profiling, with matching seeds, inputs, tool results and caps. Each workload has two control starts and two candidate starts using the same binary. Each comparison changes only `--lane-delta`. Hash checks finish before the first process. The observer records the five loaded CUDA libraries from each live PID. All 40 replies matched the recorded input and answer IDs, rendered bytes, stop behavior and task checks. Each pair matched proposal, acceptance, rollback, expert and KV counters.

| Workload and setting | Load s | Tokenize ms | Fresh prefill s | Cold TTFT s | Warm TTFT ms | Process s | Pooled tok/s | Minimum tok/s | Follow-ups tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed control | 9.139 | 33.71 | 120.322 | 121.631 | 10.53 | 141.721 | 317.440 | 301.517 | |
| Fixed packed | 9.155 | 23.49 | 119.939 | 121.248 | 10.53 | 141.132 | 317.627 | 300.764 | |
| Review control | 7.553 | 112.66 | 158.633 | 160.051 | 1,663.30 | 200.629 | 193.443 | 182.540 | 149.656 |
| Review packed | 7.489 | 103.91 | 157.501 | 158.932 | 1,659.92 | 199.429 | 193.553 | 182.395 | 149.828 |

Cold TTFT excludes model loading. Process time includes startup, all evaluation and every reply. Warm TTFT averages subsequent replies. The slowest follow-up started after 1,737.23 ms on control and 1,738.33 ms on packed. Throughput pools first-to-last visible intervals. Follow-up rates also charge the initial waits.

| Order | Control / packed prefill s | Saved prefill s | Saved TTFT s | Saved process s |
| --- | ---: | ---: | ---: | ---: |
| Review, packed first | 158.417 / 155.919 | 2.498 | 2.472 | 2.336 |
| Fixed, control first | 120.349 / 120.110 | 0.239 | 0.242 | 0.600 |
| Fixed, packed first | 120.295 / 119.768 | 0.527 | 0.523 | 0.578 |
| Review, control first | 158.848 / 159.083 | −0.235 | −0.234 | 0.066 |

Mean prefill fell by 0.383 s at 150K and 1.132 s on review. The [unprofiled chunk times](../benchmarks/v108-chunks.csv) locate the reverse review loss in the middle sweep. The first sweep saved 0.101 s, the second lost 0.354 s and the third saved 0.018 s. The final partial chunks and prefill completion differed by less than 1 ms. Mean sampled SM frequency on the packed arm was 15.23 MHz higher in the first review comparison and 15.49 MHz lower in the reverse comparison. With two pairs we cannot separate the effects of clocks, order and the change itself. Keep both orders in the result.

Each review committed 4,515 visible tokens in 2,429 rounds, with 2,085 accepts from 3,012 proposals and 615 rollbacks. Visible intervals per round were 1.857 on review and 4.191 fixed. Each review recorded 18.774 GB in expert transfers and 3.649 GB of KV transfers. In the separate profile, 1,833 [width-one and width-two rounds](../benchmarks/v108-targets.csv) occupied 13.050 s of GPU busy time. The change has no decode dispatch and the streaming deltas changed sign with order. Generation still needs 8.270 s less streaming time and 4.988 s less follow-up time including waits. Those savings overlap.

[Hardware samples](../benchmarks/v108-hardware.csv) show peak device use of 23,488 MiB, at least 66.9 GiB of available host memory and PCIe Gen3 ×8. Both arms reported minimum free VRAM of 739.71 MiB fixed and 865.71 MiB on review at reply boundaries. The 640 MiB guard remains in force. [Mean prefill utilization](../benchmarks/v108-power.csv) ranged from 99.69 to 99.80% at 300.12–306.23 W. [Software thermal slowdown](../benchmarks/v108-clock-summary.csv) was active in 2,138 of 2,158 prefill samples. Median clocks ranged from 1,335 to 1,365 MHz. All hardware protections remained enabled.

**Decision.** Keep `--lane-delta` as a reproducible experiment. Fixed prefill, TTFT and process time improved in both orders. Both review processes finished earlier, but one cold prefill and TTFT regressed. Keep v105 as the development control. Retest packing with a larger change if the combined timings warrant it. Preserve v57 and v4-slim. Neither configuration meets the joint goals. The near-250K comparisons and held-out tasks remain pending.

## v216 recurrent block sizes

The v147 and v209 review traces still dispatch the ordinary `deltaGroup<16,2,4>` for the 22,530 full recurrent steps in three sweeps. In [v209](../benchmarks/v209-shapes.csv) the state kernel took 6.231 summed seconds. Is a smaller block helpful when only 1,024 warps cover the entire state? Keep the 32,768 threads and all arithmetic fixed. Compare 32, 64 and 256 threads against 128, independently for the ordinary reader and the v108 direct four-wide reader. The latter retains its eight-step unroll.

Both studies below use the same [complete recurrent graph](../tests/recurrent_step.cu) and two-chunk exact protocol as v106. Positions 38,400, 116,736 and 181,248 use real projections, checkpoint weights and deterministic initial state. Each cell uses 24 balanced timings of eight steps. Two processes reverse sample and arm orders. A negative change means a shorter step. Each arm's comparison checks 4,759,552 words per step plus fences. The v216 idle check briefly observed 11% utilization after the initial correctness run. The next process waited for idle. The full memcheck then reported zero errors. The five [control fingerprints](../benchmarks/v216-instructions.csv) match their earlier versions.

| Layout | Threads | Median change | Control first / test first | Faster cells | Median saved µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 32 | −5.35% | −5.42 / −5.47% | 6/6 | 13.73 |
| Ordinary | 64 | −4.82% | −5.06 / −5.00% | 6/6 | 12.35 |
| Ordinary | 256 | +1.64% | +1.34 / +1.63% | 0/6 | −4.22 |
| Packed | 32 | +0.42% | +0.30 / +0.44% | 1/6 | −0.99 |
| Packed | 64 | −0.55% | −0.59 / −0.57% | 6/6 | 1.31 |
| Packed | 256 | +3.60% | +3.70 / +3.66% | 0/6 | −8.51 |

[Events](../benchmarks/v216-step.csv) · [Orders](../benchmarks/v216-summary.csv) · [Nsight Compute](../benchmarks/v216-compute.csv) · [Estimated savings](../benchmarks/v216-weights.csv)

The ordinary reader always executed 35,593,216 warp instructions at 56 registers per thread. The packed path used 30,675,968 at 63 registers. Both issued 9,502,720 global load sectors. The ordinary 64-thread reader was faster than 32 in Compute medians, while the unprofiled graphs favored 32. Use the graph timings for ranking. This experiment does not isolate how much of the change came from scheduling.

[Weighting](../tools/delta_cost216.py) applies the measured step ratios separately to each sweep's producer, reader and gate intervals with no concurrent kernels or transfers. The v209 total was 7.182 s. Exclude the snapshot copy from this weight even though replay times include it. Across v147 and v209 and both orders, ordinary 32 projects 0.363–0.400 s saved. Packed 64 projects 0.588–0.620 s against ordinary 128 across timing groups. Just 0.037–0.042 s is incremental over packed 128. Test the combined path in a single timing group before considering integration.

## v217 packing and eight-lane reduction

Compare the packed reader at 64 threads directly to the ordinary 128-thread control. In parallel, ask if [eight lanes per state row](../tests/delta_eight.cuh) can replace another shuffle with local work. Each lane owns the original partials at offsets 0, 8, 16 and 24. Accumulate four terms independently in each partial, combine first across distance 16, then 8, then finish with XOR 4, 2, 1. This retains the packed four-wide producer while changing how prepared Q/K data are read. Unlike the original v65 experiment, both eight-lane layouts consume packed inputs. The [host test](../tests/narrow_decisions.py) also checks the mapping and addition tree.

| Arm | Reader | Rows per group | Unroll | Compared with | Median change | Control first / test first | Faster cells |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | Packed, 16 lanes | 2 | 8 | Ordinary 128 | −7.05% | −7.20 / −7.36% | 6/6 |
| 2 | Packed, 8 lanes | 1 | 8 | Ordinary 128 | +7.00% | +7.05 / +6.95% | 0/6 |
| 3 | Packed, 8 lanes | 2 | 8 | Ordinary 128 | +16.16% | +16.18 / +16.15% | 0/6 |
| 5 | Packed, 8 lanes | 1 | 4 | Packed 64 | +13.69% | +13.68 / +13.80% | 0/6 |
| 6 | Packed, 8 lanes | 1 | 2 | Packed 64 | +7.54% | +7.58 / +7.47% | 0/6 |
| 7 | Packed, 8 lanes | 1 | 1 | Packed 64 | +12.28% | +12.20 / +12.29% | 0/6 |

[Events](../benchmarks/v217-step.csv) · [Order splits](../benchmarks/v217-summary.csv) · [Compute](../benchmarks/v217-compute.csv) · [Instructions](../benchmarks/v217-instructions.csv) · [Sweep estimates](../benchmarks/v217-weights.csv)

All variants passed the two-chunk exact checks and memcheck. All five control hashes match. The two-row eight-lane reader cut global load sectors from 9.50 million to 4.78 million but also halved the number of warps. Median active occupancy fell from 25.92% to 12.99% and issue activity from 26.85% to 16.12%. The one-row eight-lane reader at unroll eight preserved occupancy but had 79.71% long scoreboard stalls versus 66.08% in arm 1. No reader reported local load or store sectors. Compute ran with unmodified clocks. Offline CPU validation ran during part of v217, with no competing inference job.

**Decision.** Reject the five eight-lane configurations. Keep the 16-lane packed 64-thread candidate for a combined trial. It saved a median 17.41 µs per complete step. Applying the within-group ratios to both traces gives 0.508–0.515 s of projected review savings. The cross-group v216 estimates were larger. Retain both. The 7.05% step reduction does not establish any new request timing or generation rate. These changes are confined to standalone tests.
