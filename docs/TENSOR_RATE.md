# Would a higher Tensor Core rate help Qraft?

[BrightRaider's Universal GPU Unlock](https://github.com/BrightRaider/universal-gpu-unlock/blob/18c259aa2d6819961923525503bdbff37e874dc3/README.md) lists the RTX 3090 and reports gains for FP16 or BF16 matrix operations accumulating into FP32. Its [documentation](https://github.com/BrightRaider/universal-gpu-unlock/blob/18c259aa2d6819961923525503bdbff37e874dc3/DOCUMENTATION.md) describes synthetic throughput tests and a pre-boot mechanism. Those are the project's own claims. We reviewed the public text at that revision. No project binaries ran, no third-party code was incorporated, and the system boot configuration, firmware, clocks, power limits and driver remained unchanged.

The relevant distinction is the instructions Qraft actually executes. [NVIDIA's Ampere guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#improved-tensor-core-operations) describes separate matrix formats and instruction shapes. A float result alone does not identify a Tensor Core operation. Nor does a GPU's P-state indicate how busy those units are. See the independent [clock study](DEVICE_CLOCKS.md).

## Which operations could benefit?

The [static check](../benchmarks/v71-math.csv) disassembles the same v71 executable used for timing. It covers the 67 selected grouped Q8, routed, activation and staging functions in [the instruction comparison](../benchmarks/v71-instructions.csv) plus the draft tiles and window attention. None of those 67 prefill functions has a matrix instruction. The Q8 path preserves the rounded product of each activation and its original scale, then accumulates with the signed code. Replacing this arithmetic with a reduced-precision matrix instruction would require independent quality and sampling qualification.

The [proposal model](../src/dflash.cuh) is different. Its [BF16 projections](../src/draft_mma.cuh) execute HMMA with FP32 accumulators. The [draft attention window](../src/draft_window.cuh) uses TF32, so we keep it separate from the project's FP16 and BF16 claim.

The [measured GPU intervals](../benchmarks/v71-tensor-time.csv) use four full NVTX prefill sweeps, 1,919 live draft ranges and 2,429 verification ranges in a four-turn session. The four sweeps contained zero launches of the observed BF16 and TF32 kernel families. Each live draft contained 36 custom BF16 projections. Across all live drafts these took 1.444 seconds. Another 0.100 seconds of cuBLAS BF16 work fell completely inside draft ranges. The two TF32 window kernels took 0.267 seconds in total. We exclude 4,516 other groups of 36 projections, consistent with warm-up and the diagnostic replay of every output token. The trace records 28 cuBLAS BF16 kernels lasting 1.86 ms inside verification ranges. Containment does not establish which stream launched them.

If the entire 1.544 seconds of these live BF16 kernels ran twice as fast with zero other changes, the saving would be **0.772 seconds per four-turn review**. This is an intentionally optimistic sensitivity test. It halves loads, synchronization and stores too. Actual performance also depends on overlap and the remaining verifier work. A change in device peak math throughput alone would leave most of those costs in place. This measurement gives no basis for expecting a comparable improvement to cold prefill.

## Testing the live shapes on an unmodified RTX 3090

The [new probe option](../tests/draft_mma.cu) selects one shape and thread configuration per live projection type. The captured grid dimensions match the session. The probe packs seeded, small integer BF16 weights and inputs, checks the FP32 output including a guard float against cuBLAS and exits after one call per shape. All 272,384 results matched exactly. This is a layout and arithmetic check with synthetic values. The real proposal results were checked separately in [the full session](FUSED_PANEL.md#full-requests).

[Nsight Compute](../benchmarks/v71-tensor-compute.csv) collected the following counters with clock control disabled. It replayed each kernel nine times to collect counters. The last column comes from the actual live draft ranges in Nsight Systems. Keep the isolated durations and application costs separate.

| Output × input, positions | Probe µs | DRAM read MB | DRAM throughput | Tensor pipe active | Waiting on long scoreboard | Live sum ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6,144 × 2,048, 8 | 31.872 | 25.206 | 86.23% | 4.46% | 93.35% | 581.42 |
| 2,048 × 6,144, 8 | 33.664 | 25.329 | 82.11% | 4.22% | 87.04% | 310.73 |
| 2,048 × 2,048, 8 | 13.024 | 8.456 | 72.91% | 3.65% | 85.28% | 233.44 |
| 512 × 2,048, 8 | 5.856 | 2.146 | 39.70% | 2.04% | 61.03% | 80.96 |
| 26,624 × 2,048, 7 | 124.928 | 109.363 | 94.93% | 4.92% | 97.03% | 237.76 |

DRAM throughput and Tensor pipe activity are percentages of sustained peak over elapsed cycles. The scoreboard figure measures warp stalls from long-latency dependencies per active warp. It has a different denominator. The three percentages cannot be added. Each kernel used 40 registers per thread with no measured local loads.

The largest weight matrix contains 109.052 MB. Reading it once per live head invocation implies about 880 GB/s of logical weight bandwidth. The isolated head read about one matrix from DRAM. Its math-pipe throttling counter was 0.33%. The three main hidden projections also spend much more time waiting for data than contending for math issue. These narrow products have only seven or eight positions over which to reuse a weight.

**Decision.** Keep the stock configuration. The measured evidence points toward reducing weight traffic and the number or cost of target verification rounds. Revisit device math throughput only if a separately validated change moves a large share of end-to-end work to a saturated matrix path. No estimate here tests or validates the linked project's claimed behavior.

[Reproduce the checks](../benchmarks/README.md#tensor-core-rate-on-the-stock-driver) · [Prefill and verification costs](FUSED_PANEL.md#where-the-full-trace-spent-time)
