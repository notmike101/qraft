# Format-specific expert down projections

[Reproduction](../benchmarks/README.md#v86-through-v89-down-projections-and-residual-mixing) · [Control](QUAD_ROUTES.md) · [Next experiment](PACKED_NORM.md)

The 32-route gate left about 17 seconds in routed down projections on the review. We tested whether the best down kernel depends on its quantization format. The Q6_K change worked in isolation. Two independent pairs per workload could not show a consistent reduction in cold latency. Keep `--q6-blocks` off for now.

## v86 strip test

Hold the v85 gate constant. Q5_K and Q6_K operate on disjoint layers so a single test dispatches on format. Q5_K uses four output rows and widens the main grid from 16 to 32 routes. Q6_K retains the four-row, 16-route shape and requests four resident blocks per SM instead of three in the launch bounds. This constrains register allocation without guaranteeing occupancy. Keep the residual grids and scatter.

[Two seeds](../benchmarks/v86-strip.csv) used synthetic FP32 inputs, the actual weights of eight layers and the frozen review's expert choices at five starting positions. Six additional constructed distributions exercise boundaries. Each comparison checks 50,331,648 ranked output words, guard regions and the 425,472-byte spare workspace. CUDA events include three complete 3,072-position strips per timing. Compare medians of five passes per order within each seed, layer and start. Exclude constructed cases from the following win counts. Compute Sanitizer reported no errors on the two profiler cases.

| Main product | Faster [pairs](../benchmarks/v86-summary.csv) | Median strip change | Down kernels, ms | Main registers per thread | Achieved occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q5_K wider grid | 29/40 | −0.055% | 4.605 → 4.477 | 168 → 255 | 24.17 → 16.36% |
| Q6_K four blocks | 120/120 | −1.076% | 5.866 → 5.757 | 166 → 128 | 24.04 → 32.62% |

The last three columns come from [98 Nsight Compute launches](../benchmarks/v86-compute.csv) covering two windows per arm at position 130,816 on layers 2 and 25. Q6 down warp instructions rose from 2,539 to 2,574 million while DRAM reads fell from 905.64 to 869.99 MB, with no local loads. [Instruction fingerprints](../benchmarks/v86-instructions.csv) matched the earlier probes and engine. Only Q6_K warranted an integrated trial.

## v87 full review trace

In a fresh process with the same v85 memory policy, [all 493 existing kernels](../benchmarks/v87-instructions.csv) retained their machine code. The new kernel matched v86. Nsight Systems recorded [3,000 main Q6 launches](../benchmarks/v87-pairs.csv) across the three sweeps. Their summed duration fell from 9.881 s to 9.308 s versus the archived v85 profile. Unchanged Q5 grids also sped up from 4.325 to 4.237 s. [Exclusive kernel intervals](../benchmarks/v87-timeline.csv) fell from 72.38 to 70.68 s in Q8 and 43.32 to 42.07 s in routed work. [Sweep spans](../benchmarks/v87-sweeps.csv) fell from 160.82 to 157.18 s. Only about 1.01 s of H2D was outside kernels, with unchanged 22.34 GB H2D and 183.05 GB D2D. The difference between these separate profiler runs includes substantial variation outside the changed kernels.

## Independent starts

[All 40 replies](../benchmarks/v87-trials.csv) come from eight unprofiled processes. Each workload ran both orders with just one switch changed. Times in seconds except tokenization in ms. Request TTFT starts after initialization. Process time includes startup and every reply. Load includes model time.

| Workload and switch | Model | Load | Tokenize ms | Prefill | Cold TTFT | Process | Visible tok/s | Worst reply | Follow-ups with waits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 150K off | 6.170 | 9.125 | 36.16 | 122.776 | 124.090 | 143.996 | 316.77 | 298.55 | — |
| 150K on | 6.193 | 9.032 | 25.88 | 122.777 | 124.091 | 143.985 | 316.35 | 299.22 | — |
| Review off | 5.942 | 7.416 | 96.54 | 161.732 | 163.159 | 203.828 | 192.81 | 181.65 | 149.22 |
| Review on | 6.019 | 7.504 | 97.99 | 161.419 | 162.855 | 203.669 | 192.69 | 181.34 | 149.28 |

Paired prefill savings were −0.079 and +0.078 s at 150K, +1.713 and −1.087 s on the review. Review process savings also reversed (+1.415 and −1.098 s). Review SM clock differences of +1.10% and −1.00% tracked the sign. [Software thermal slowdown](../benchmarks/v87-clock-summary.csv) was present in 2,172 of 2,186 prefill samples. Each fixed arm missed 300 tok/s once on seed 17. Review follow-up TTFT median / max went from 1.734 / 1.745 to 1.724 / 1.742 s.

[Checks](../benchmarks/v87-checks.csv) covered route and draft audit bytes. Output IDs, bytes, stops and task checks matched. Each review used 2,429 rounds, accepted 2,085 of 3,012 proposals and rolled back 615 times. The same 8,972 expert and 445,474 KV misses required 18.77 and 3.65 GB respectively. Minimum boundary headroom was 697.36 MiB fixed and 823.36 MiB review. [Host availability](../benchmarks/v87-hardware.csv) stayed above 66 GiB. No change to the qualified path.

## Can large Q8 products share scale work?

[Disassembly](../benchmarks/v87-opcodes.csv) and [dynamic instruction counts](../benchmarks/v87-mix.csv) agree with all twelve matching v80 Compute captures. At input width 2,048, each warp executes 4,096 FMUL and 4,096 FFMA out of 9,760 instructions (83.93%). Only 256 instructions (2.62%) convert scales. At width 4,096 those fractions are 85.39% and 2.67%. Instruction share alone cannot predict time savings. Exact results require a rounded input times scale before multiplication by the code.

[Scanning 80 checkpoint tensors](../benchmarks/v87-scales.csv) for identical FP16 scale bits at the same input block found few opportunities among nearby output rows. For the 2,048 × 12,288 projection (29.23 summed seconds), duplicates accounted for 0.805%, 3.920% and 14.824% in groups of 4, 16 and 64. Across all 12,288 rows that rises to 96.115%. A dense table of distinct scaled FP32 inputs would still average 955 MiB per 256 positions per layer. The [estimated writes](../benchmarks/v87-reuse-budget.csv) over 751 full chunks are 22.56 TB here, another 6.98 TB at 2,048 × 8,192 and 42.46 TB at 4,096 × 2,048, before reads. These are modeled bytes. We ruled out that materialization and tested [eliminating intermediate writes in the mixer](PACKED_NORM.md) instead.
