# Performance on the RTX 3090

[Recorded rates](../README.md#benchmarks) · [Protocol and raw data](../benchmarks/README.md) · [Architecture](ARCHITECTURE.md)

## Where the streaming time went

All stages below used the same 150,000-token coding fixture. A row represents a whole build and may combine several changes. Small differences can reflect ordinary clock and timing variation. The [full history](../benchmarks/history.csv) includes regressions and side experiments.

| Build | Pooled visible tok/s | Mean prefill | Main experimental change |
|---|---:|---:|---|
| v4-slim | 152.68 | 198.96 s | Scalar generation with resident expert caching and a paged prefix |
| v6 | 174.59 | 202.33 s | BF16 proposal model, target feature taps, grouped verification and graph replay |
| v8 | 199.51 | 200.23 s | Fused residual work, draft vocabulary informed by the prompt, grouped expert products |
| v10 | 214.74 | 185.65 s | Fused routing, grouped sparse attention, wider prefill sweeps |
| v14 | 218.72 | 169.49 s | Batched dense prefill, CPU weight packing, protected experts, joint gate and up projections |
| v18 | 230.31 | 169.23 s | Grouped draft queries, overlapping expert transfers, confidence and cost based verification widths |
| v23 | 241.14 | 162.84 s | Shared projection launches, page filtering and interleaved expert work |
| v25 | 247.60 | 163.13 s | Reuse activations across four output rows per warp |
| v29 | 255.09 | 163.62 s | BF16 draft Tensor Core kernels and packed arithmetic improvements |
| v30 | 259.92 | 162.83 s | Signed six-bit layouts for expert and vocabulary projections |
| v32 | **265.57** | **162.38 s** | Distributed warp sums and TF32 draft attention |

The twelve replies took 27.84 seconds of streaming on v4-slim, 24.34 on v6, 16.35 on v30 and 16.00 on v32. Faster verification accounts for much of the improvement after v6. The number of target rounds actually grew from 1,064 in v6 to 1,090 in v32. Time per verification fell from 19.55 ms to 12.78 ms.

The final step from v30 to v32 saved about 0.35 seconds across those twelve replies. Most of that change came from drafting, which fell from 1.894 to 1.638 ms per round. The prefill difference of 0.45 seconds falls within the 1.44-second spread of the two v32 trials.

## What the profilers measured

NVIDIA Nsight Systems captured four verification rounds for each configuration using 32,768 draft rows to leave tracing headroom. Regular throughput measurements use 65,536. Kernel durations can overlap. The sums below describe the captured work and cannot be added directly to predict request latency.

| Summed kernel time | Control flags | Both v32 changes |
|---|---:|---:|
| Draft attention including normalization | 1.490 ms | 0.556 ms |
| Expert down projections, 160 calls | 5.612 ms | 5.411 ms |
| Target output projection, four calls | 3.069 ms | 3.470 ms |
| Expert bank and KV cache | 4.061 ms | 4.072 ms |
| Entire capture span | 63.718 ms | 62.932 ms |

[Systems trace summary](../benchmarks/v32-traces.txt) includes explicit CUDA copies. Mapped host-memory accesses can occur outside those copy calls.

Nsight Compute replayed two Q6 down projections. Each thread still used 96 registers. Theoretical occupancy was 41.67% and achieved occupancy was 37.19–37.94%. The draft score and value kernels reached 52.04% and 55.19%. The [warp reduction](../src/warp_finish.cuh) sped up these expert products without reducing the measured register count.

## Hardware use and expert traffic

[Unprofiled hardware samples](../benchmarks/v32-host.txt) showed median GPU utilization of 100% during prefill and 98% during generation. Host activity peaked around eight logical cores during loading and averaged roughly one core during generation. The link operated at PCIe Gen3 ×8. Sampled median GPU receive rates during generation were 389 and 290 MiB/s for the two runs.

Each v32 start requested 934 expert fills and 94,321 KV pages across six replies. The engine counted 1.284 MB of expert and KV requests per visible interval, compared with 1.285 MB in v30. These are requested payload sizes, not physical bus counters. The fixed session stopped each reply with at least 748 MiB free. WDDM reported peak dedicated and shared allocations of about 22,852 and 23,626 MiB. Pinned host buffers contribute to shared allocations. Sampling cannot exclude transient paging.

A separate experiment protected 16 experts per layer instead of 96 on a discussion that grew beyond 256K. It reduced requested expert data by 7.17 GB and saved 0.84 seconds over three follow-ups. Total process time rose from 327.53 to 328.13 seconds. One pair does not support changing the default. Sharing the target vocabulary matrix with the draft in v26 also freed cache slots, but speed fell from 247.60 to 246.82 tok/s. The dedicated draft matrix remained in use.

## Correctness checks

- All three [fixed builds](../benchmarks/coding150k.csv) matched the prompt fingerprint, per-seed output fingerprints and complete rendered stdout across two starts. The [recordings](../benchmarks/recordings.json) identify the historical binaries.
- The v32 target test matched 5,959,680 logits at each width of 1, 2, 3, 4, 6 and 8. Rollback passed 29 cases, including checks across 7,201,280 divergent logits. Forced loads triggered 89,898 plane comparisons.
- The [draft probe](../benchmarks/v32-probe.txt) measured 0.00349 relative L2 error across 11,010,048 proposal logits, with exact repeatability. The change is confined to the proposal path.
- Preserving target output also preserves existing mistakes. Seed 17 failed an included assertion. Seeds 17, 19 and 20 failed fractional-input probes. Independent integer probes passed.

## Remaining bottleneck

At 3.90 visible intervals per verification round, reaching 305.351 tok/s requires about 12.77 ms per complete round. The [measured total](../benchmarks/v32-cost.txt) was 14.68 ms. Target verification alone occupied 12.78 ms. Further improvements need to reduce verification cost, increase committed output per round, or both. The 192K agent replay also exposes much heavier expert traffic, so a change that wins on the fixed prompt needs a separate agent measurement.
