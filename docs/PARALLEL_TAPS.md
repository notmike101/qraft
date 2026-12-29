# Parallel preparation for the recurrent layers

[Reproduction](../benchmarks/README.md#v104-recurrent-step-replay) · [Recurrent replay](../tests/recurrent_step.cu) · [Probe kernels](../tests/prompt_taps.cuh) · [Trace attribution](../benchmarks/v103-convolution.csv)

## v104 complete recurrent step

The review has 751 full chunks and 30 recurrent layers. In v103 the 22,530 stride-one convolutions took 2.645 seconds with no other kernels active. A separate stride-three convolution shares their launch dimensions and accounted for another 0.151 seconds. Keep that second operation unchanged.

The original [stride-one kernel](../src/linear.cuh) assigns one channel per thread and advances 256 positions in order. Its 32 blocks can occupy at most 32 of the GPU's 82 SMs. The first experiment compared blocks of 128, 64 and 32 threads against 256. All computed the same 8,192 channels and updated history in place.

A second experiment used the existing [verifier preparation kernel](DIRECT_JOURNAL.md). Each head and position can read its own four taps if the projected input stays immutable and the preceding three raw rows remain available. The convolution, activation, normalization and beta/decay preparation can then run in parallel across time. Only the last position writes the new three history rows. The subsequent recurrent update still processes tokens in order. We compared the existing kernel with vector loads of four coefficients per channel and with vector loads plus four positions per thread.

### Inputs and checks

The [v90 replay files](PROJECTION_ISSUE.md) contain real packed activations and Q8 projection outputs for layers 2, 6 and 14 at positions 38,400, 116,736 and 181,248 respectively. The probe uses the original convolution, decay, bias and gate normalization tensors and computes beta/alpha from the matching model weights and packed inputs. This auxiliary projection uses the replay Q8 kernel. The initial history and state are deterministic synthetic values. Repeating a captured chunk tests history carry. Only engine trials establish parity on the actual conversation.

Every arm matched the control on two consecutive steps per capture. Each step compared 4,759,552 words including the prepared projection, untouched gate columns, beta and decay, three history rows, recurrent state and final gated result. Separate checks covered immutable raw inputs, scratch padding and buffer fences. Compute Sanitizer memcheck reported zero errors. [Five compiled instruction fingerprints](../benchmarks/v104-instructions.csv) matched the engine.

### Measurements

[All timings](../benchmarks/v104-step.csv) · [Order comparisons](../benchmarks/v104-summary.csv) · [Nsight Compute counters](../benchmarks/v104-compute.csv)

Each CUDA Graph measures eight consecutive steps, starting after input projections and ending after the output gate. The elapsed interval includes every history snapshot, preparation, grouped state update and gate. Initial input copies and graph construction are outside the events. Two independent processes reverse the sample order. Each group has its own identical control and uses 24 balanced passes per capture. A cell is one seed and capture. Lower is faster.

| Arm | Change | Faster cells / 6 | Median time change | Control first / test first | Median saving per step |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 128 threads | 5 | −0.72% | −0.67% / −0.67% | 2.46 μs |
| 2 | 64 threads | 6 | −0.78% | −0.77% / −0.73% | 2.69 μs |
| 3 | 32 threads | 6 | −0.75% | −0.62% / −0.66% | 2.56 μs |
| 5 | Existing parallel preparation | 6 | −25.28% | −25.27% / −25.25% | 85.76 μs |
| 6 | Vector coefficients | 6 | −25.30% | −25.24% / −25.16% | 85.54 μs |
| 7 | Vector coefficients, four positions | 6 | −25.34% | −25.40% / −25.44% | 86.40 μs |

Compute measured 106.144 μs for the original convolution and 14.656 μs for its preparation kernel at the median of the three captures in arm 0. Reducing the block to 64 threads left 77.58% long scoreboard stalls and just 4.54% issue activity. The existing parallel preparation kernel took 29.536 μs with 43.65% issue activity. The four-position kernel reached 24.736 μs, but the two alternatives had nearly identical complete step timings. These diagnostic kernel times exclude the history copy. The graph comparisons include it.

**Decision.** Use arm 5 in the engine trial. Its existing CUDA implementation is within 0.1 percentage point of both new parallel variants on the complete step. Scaling the replay median by 22,530 steps suggests about 1.93 seconds of review savings before changes in clocks, cache behavior and graph overhead. This estimate does not measure request latency.
