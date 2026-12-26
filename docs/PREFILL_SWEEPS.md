# Where long prompts spend time

[Performance goal](PERFORMANCE_GOAL.md) · [v57 baseline](PACKED_ACTIVATIONS.md) · [Replay instructions](../benchmarks/README.md#v58-prefill-investigation)

This study uses one Windows RTX 3090 and Qraft's standalone CUDA verifier. The target is the two-shard Qwen4-35B-A3B `UD-Q4_K_XL` model. DFlash2 has a 26,624-row proposal table. The target samples all 248,320 logits. All results use fresh processes. The fixed exercise has five subsequent prefix hits per process. The coding session has three subsequent tool turns.

## Control replay

We reran the archived [v57 executable](https://github.com/notmike101/qraft/commit/ba2c2ac) with [unchanged options](../benchmarks/v57-args.json) and the frozen 74-file review. [Per-turn measurements](../benchmarks/v58-controls.csv) matched the historical prompt and generated IDs, output bytes, stop conditions, round counts, widths, expert misses and KV requests. The task checks gave the same results. Output agreement preserves [known limitations](PACKED_ACTIVATIONS.md#correctness-and-scope).

| Workload | Archived v57 prefill | Replay prefill | Archived visible tok/s | Replay visible tok/s |
| --- | ---: | ---: | ---: | ---: |
| 150,000 fixed | 155.85 s | 156.81 s | 316.32 | 316.62 |
| 192,574 opening through 199,194 occupied | 209.55 s | 209.58 s | 186.73 | 186.82 |

The fixed historical result combines two processes. The replay is one independent start per workload. First-token waits were 158.13 s and 211.01 s respectively. The three tool follow-ups delivered 143.98 tok/s including first-token waits. Pooled generation divides visible intervals by total first-to-last time. It excludes the first token in every reply. The complete agent conversation had 4,515 visible tokens and 4,511 intervals.

## Where the GPU spends the time

The Nsight Systems capture traces the actual opening from process launch through the 1,536-token first reply. It uses the archived executable with only the number of turns changed. Graph nodes are traced individually. The microbenchmark compiled on the CPU during part of this diagnostic capture. The unprofiled controls and trials ran separately. Timings from profilers are diagnostic.

### Fresh prefill

[Four sweeps](../benchmarks/v58-sweeps.csv) cover 751 full chunks of 256 tokens. They account for 192,256 of the opening tokens. The final 318 tokens are part of the full request timing and outside this sweep breakdown. Kernel time per chunk rose from 266.65 to 285.15 ms as the occupied context grew.

| [CUDA kernel](../benchmarks/v58-shapes.csv) | Summed seconds | Share of kernel time |
| --- | ---: | ---: |
| Routed expert products, `matrixExpert` | 71.83 | 34.80% |
| General packed Q8, `packedMatrix` | 47.87 | 23.19% |
| Existing large Q8 specializations, `staticPrompt` | 41.40 | 20.05% |
| Sparse attention, `attendTile` | 12.47 | 6.04% |
| Recurrent update, `delta` | 11.18 | 5.42% |

The sweeps span 208.362 s. At least one kernel ran for 206.396 s. CUDA logged 29.64 GB of explicit host-to-device copies in 4.603 s. Of that time **3.938 s overlapped kernels**. The rest of the sweep wall time breaks down into 0.665 s with H2D outside kernels, 0.446 s of other copy-only time and 0.855 s in neither. CPU n-gram gather ranges totaled 0.391 s inside these sweeps. These intervals are measured by taking unions of timestamp ranges. Simultaneous work can contend for bandwidth. The copy columns omit GPU reads of mapped host memory.

Eliminating every general packed Q8 launch for free would still leave over 160 s of sweep time at unchanged costs elsewhere. The 135 s opening target requires gains from additional kernels.

### First reply

The trace contains [851 target rounds](../benchmarks/v58-targets.csv). Widths one and two account for 661 rounds and 68.97% of target range time. Width one means only the pending token goes to the target. Width two checks one proposal as well. [Per-kernel totals](../benchmarks/v58-nodes.csv) put the input projections and expert gates high on both lists.

| Width | Rounds | Mean target range | Mean time with kernels active | Mean expert copies | Mean page fill |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 269 | 7.464 ms | 6.388 ms | 0.345 ms | 0.119 ms |
| 2 | 392 | 9.581 ms | 8.256 ms | 0.575 ms | 0.245 ms |

Expert copies took 0.528 s across all widths, of which 0.100 s overlapped the resident gate kernels. Page fills took 0.227 s. These kernels access mapped memory, so use requested bytes and sampled PCIe traffic alongside their durations. Across all widths the graph launch API ranges alone totaled 0.950 s under tracing. Profiler overhead can be substantial here. Extrapolating those host intervals to a production launch saving would be misleading.

## Testing narrower Q8 projections

The `--shape-q8` experiment makes the input width and stride compile-time constants for five projection shapes in batches of 256 and 240. The 260-row matrix has only one valid warp in its last block. The inverse projection skips the four injection values at the end of each input row. The kernel keeps the FP32 multiply order and XOR reduction. It leaves short verifier batches, expert routing, checkpoints and sampling unchanged.

[Two microbenchmark processes](../benchmarks/v58-projection.csv) use model weights and generated finite inputs. Each arm first compares the entire output and guard bytes against the existing dispatcher. Eight timed passes per process alternate forward and reverse order. Each timed sample cycles through six copies of the packed weight tensor. We compare medians within each process and order, then take the median of the four relative reductions. The 64-position experiments stay outside the dispatcher.

| Input → output | 256-token reduction | Worst of four | 240-token reduction |
| --- | ---: | ---: | ---: |
| 4096 → 2048 | 8.14% | 8.05% | 8.16% |
| 8192 → 260 | 16.27% | 13.03% | 15.42% |
| 256 → 8192 with stride 260 | 12.31% | 11.21% | 10.94% |
| 2048 → 512 | 6.09% | 4.19% | 5.62% |
| 512 → 2048 | 9.09% | 8.01% | 8.82% |

[Nsight Compute](../benchmarks/v58-compute.csv) profiled both implementations at 256 positions for each tensor. The 8192 → 260 launch cut registers per thread from 167 to 96 and raised achieved occupancy from 20.06% to 31.63%. Executed instructions fell from 52.29 to 47.55 million. DRAM read traffic rose from 12.06 to 24.95 MB. All five specializations reduced instructions and increased occupancy, with zero local load sectors measured. DRAM counters may exclude writes held in cache. Profiled times are separate from the CUDA event comparison.
