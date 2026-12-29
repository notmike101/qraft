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
